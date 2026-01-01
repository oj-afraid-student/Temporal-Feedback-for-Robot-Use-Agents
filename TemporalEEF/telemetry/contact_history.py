from __future__ import annotations

from collections import deque
import copy
import functools
import importlib
import math

from . import finger_contact
from .window import _force_imbalance, _patch_travel, _summarize_window

SCHEMA = 'temporal_eef-contact-v1'
WINDOW_STEPS = 512
CONTACT_BUFFER_SIZE = 256
MAX_REPORTED_POINTS = 32
MIN_CONTACT_FORCE_N = 1.0
FINGER_IDS = tuple(
    (arm, joint, 'link' + joint[-1])
    for arm in ('left_arm', 'right_arm')
    for joint in ('joint7', 'joint8')
)


def install_before_create():
    return finger_contact.install_before_create()


def _to_python(value):
    for method in ('clone', 'detach', 'cpu', 'numpy', 'tolist'):
        fn = getattr(value, method, None)
        if callable(fn):
            value = fn()
    return value


def _finite_scalar(value):
    if isinstance(value, bool):
        raise ValueError('Expected finite number')
    output = float(value)
    if not math.isfinite(output):
        raise ValueError('Expected finite number')
    return output


def _numeric_vector(value):
    if len(value) != 3:
        raise ValueError('Expected three-vector')
    return [_finite_scalar(v) for v in value]


def _single_value(value):
    return _finite_scalar(
        value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
    )


def _buffer_indices(counts, starts, capacity):
    counts, starts = _to_python(counts), _to_python(starts)
    if (
        len(counts) != 1
        or len(starts) != 1
        or not counts[0]
        or len(counts[0]) != len(starts[0])
    ):
        raise ValueError('Expected exactly one sensor')
    indices = set()
    for count, start in zip(counts[0], starts[0]):
        count = _finite_scalar(count)
        if count != int(count) or count < 0:
            raise ValueError('Invalid contact offsets')
        if count == 0:
            continue
        start = _finite_scalar(start)
        if start != int(start) or start < 0:
            raise ValueError('Invalid contact offsets')
        count, start = int(count), int(start)
        if start + count > capacity:
            raise OverflowError('Contact buffer overflow')
        indices.update(range(start, start + count))
    return sorted(indices), len(indices) >= capacity


def _link_pose(art, env_idx, body):
    index = list(art.body_names).index(body)
    finger_transform = _to_python(art.root_physx_view.get_link_transforms())[env_idx][index]
    if len(finger_transform) != 7:
        raise ValueError('Expected PhysX transform')
    position = _numeric_vector(finger_transform[:3])
    quaternion = [_finite_scalar(x) for x in finger_transform[3:]]
    magnitude = math.sqrt(sum(x * x for x in quaternion))
    if not math.isfinite(magnitude) or magnitude <= 1e-12:
        raise ValueError('Invalid quaternion')
    return position, [x / magnitude for x in quaternion]


def _local(point, transform):
    if transform is None:
        return None
    position, (x, y, z, w) = transform
    v = [point[i] - position[i] for i in range(3)]
    x, y, z = -x, -y, -z
    cross = [y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]]
    double_cross = [
        y * cross[2] - z * cross[1],
        z * cross[0] - x * cross[2],
        x * cross[1] - y * cross[0],
    ]
    return _numeric_vector([v[i] + 2 * w * cross[i] + 2 * double_cross[i] for i in range(3)])


def _missing_contact(identity, reason):
    arm, joint, body = identity
    return {
        'arm_name': arm,
        'joint_name': joint,
        'body_name': body,
        'status': 'unavailable',
        'reason_code': reason,
        'normal_resultant_w_n': None,
        'normal_magnitude_n': None,
        'friction_resultant_w_n': None,
        'friction_magnitude_n': None,
        'contact_above_threshold': None,
        'contacts': [],
        'friction_anchors': [],
        'detail_status': 'unavailable',
        'friction_status': 'unavailable',
        'buffer_saturated': None,
        'detail_output_truncated': False,
        'friction_output_truncated': False,
    }


def _capture_contact(view, dt, identity, transform=None):
    row = _missing_contact(identity, 'finger_contact_unavailable')
    contact_center = None
    saturated = False
    inconsistent_force = False
    try:
        normal = finger_contact._contact_force(view, dt)
        magnitude = _finite_scalar(math.hypot(*normal))
        row.update(
            normal_resultant_w_n=normal,
            normal_magnitude_n=magnitude,
            contact_above_threshold=magnitude >= MIN_CONTACT_FORCE_N,
        )
    except Exception:
        pass
    try:
        forces, points, normals, distances, counts, starts = view.get_contact_data(
            dt=dt
        )
        forces, points, normals, distances = map(
            _to_python, (forces, points, normals, distances)
        )
        capacity = min(
            len(forces), len(points), len(normals), len(distances), CONTACT_BUFFER_SIZE
        )
        indices, full = _buffer_indices(counts, starts, capacity)
        if (
            not indices
            and row['normal_magnitude_n'] is not None
            and row['normal_magnitude_n'] > 1e-8
        ):
            inconsistent_force = True
            raise ValueError('Net force contradicts empty contact details')
        saturated |= full
        contacts = []
        for index in indices:
            point = _numeric_vector(points[index])
            contacts.append(
                {
                    'point_w_m': point,
                    'normal_w': _numeric_vector(normals[index]),
                    'normal_force_n': _single_value(forces[index]),
                    'separation_m': _single_value(distances[index]),
                    'point_finger_m': _local(point, transform),
                }
            )
        row.update(
            contacts=contacts[:MAX_REPORTED_POINTS],
            detail_status='partial' if full else 'available',
            detail_output_truncated=len(contacts) > MAX_REPORTED_POINTS,
        )
        if not full and row['normal_resultant_w_n'] is not None:
            aggregate = _numeric_vector(
                [
                    sum(c['normal_force_n'] * c['normal_w'][i] for c in contacts)
                    for i in range(3)
                ]
            )
            discrepancy = math.hypot(
                *[aggregate[i] - row['normal_resultant_w_n'][i] for i in range(3)]
            )
            inconsistent_force = discrepancy > 1e-4 + 1e-3 * row['normal_magnitude_n']
            if inconsistent_force:
                row['detail_status'] = 'partial'
        if contacts and transform is not None and not full and not inconsistent_force:
            weights = [abs(c['normal_force_n']) for c in contacts]
            if sum(weights) == 0:
                weights = [1.0] * len(contacts)
            contact_center = _numeric_vector(
                [
                    sum(c['point_finger_m'][i] * w for c, w in zip(contacts, weights))
                    / sum(weights)
                    for i in range(3)
                ]
            )
    except OverflowError:
        saturated = True
        row.update(
            detail_status='unavailable', contacts=[], detail_output_truncated=False
        )
        contact_center = None
    except Exception:
        row.update(
            detail_status='unavailable', contacts=[], detail_output_truncated=False
        )
        contact_center = None
    try:
        forces, points, counts, starts = view.get_friction_data(dt=dt)
        forces, points = _to_python(forces), _to_python(points)
        indices, full = _buffer_indices(
            counts, starts, min(len(forces), len(points), CONTACT_BUFFER_SIZE)
        )
        saturated |= full
        anchors = [
            {'point_w_m': _numeric_vector(points[i]), 'force_w_n': _numeric_vector(forces[i])}
            for i in indices
        ]
        row.update(
            friction_anchors=anchors[:MAX_REPORTED_POINTS],
            friction_output_truncated=len(anchors) > MAX_REPORTED_POINTS,
            friction_status='partial' if full else 'available',
        )
        if not full:
            vector = _numeric_vector(
                [sum(a['force_w_n'][i] for a in anchors) for i in range(3)]
            )
            magnitude = _finite_scalar(math.hypot(*vector))
            row.update(friction_resultant_w_n=vector, friction_magnitude_n=magnitude)
    except OverflowError:
        saturated = True
        row.update(
            friction_status='unavailable',
            friction_anchors=[],
            friction_output_truncated=False,
            friction_resultant_w_n=None,
            friction_magnitude_n=None,
        )
    except Exception:
        row.update(
            friction_status='unavailable',
            friction_anchors=[],
            friction_output_truncated=False,
            friction_resultant_w_n=None,
            friction_magnitude_n=None,
        )
    if inconsistent_force and row['friction_status'] != 'unavailable':
        row.update(
            friction_status='partial',
            friction_resultant_w_n=None,
            friction_magnitude_n=None,
        )
    row['buffer_saturated'] = (
        saturated
        if row['detail_status'] != 'unavailable'
        or row['friction_status'] != 'unavailable'
        or saturated
        else None
    )
    complete = (
        row['normal_magnitude_n'] is not None
        and row['detail_status'] == row['friction_status'] == 'available'
    )
    any_data = (
        row['normal_magnitude_n'] is not None
        or row['detail_status'] != 'unavailable'
        or row['friction_status'] != 'unavailable'
    )
    row.update(
        status='available' if complete else 'partial' if any_data else 'unavailable',
        reason_code=None
        if complete
        else 'contact_buffer_saturated'
        if saturated
        else 'contact_force_mismatch'
        if inconsistent_force
        else 'contact_channel_unavailable',
    )
    return row, contact_center


def _registered_links(env):
    from pxr import Usd, UsdPhysics

    stage = getattr(env, 'stage', None)
    if stage is None:
        stage = importlib.import_module('omni.usd').get_context().get_stage()
    if stage is None:
        raise RuntimeError('USD stage unavailable')
    body_paths = set()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        target = prim
        current = prim
        while current and str(current.GetPath()) != '/':
            if current.HasAPI(UsdPhysics.RigidBodyAPI):
                if (
                    UsdPhysics.RigidBodyAPI(current).GetRigidBodyEnabledAttr().Get()
                    is not False
                ):
                    target = current
                break
            current = current.GetParent()
        body_paths.add(str(target.GetPath()))
    if not body_paths:
        raise RuntimeError('Collision registration unavailable')
    return sorted(body_paths)


def _make_contact_view(backend, path, registration_paths):
    body_paths = sorted(set(registration_paths) - {path})
    if not body_paths or any(
        not p.startswith('/') or any(c in p for c in '*[]{}()+?|\\') for p in body_paths
    ):
        raise ValueError('Exact collision registration paths unavailable')
    contact_view = backend.create_rigid_contact_view(
        path, filter_patterns=body_paths, max_contact_data_count=CONTACT_BUFFER_SIZE
    )
    if int(contact_view.sensor_count) != 1 or int(contact_view.filter_count) != len(
        body_paths
    ):
        raise ValueError('Contact registration coverage mismatch')
    if not contact_view.check():
        raise ValueError('Invalid contact view')
    return contact_view


def _unwrap_simulator(env):
    simulator = getattr(env, 'sim', None)
    return getattr(simulator, 'unwrapped', simulator)


def _step_token(env):
    native = _unwrap_simulator(env)
    for candidate in (getattr(native, 'sim', None), native):
        value = getattr(candidate, 'current_time_step_index', None)
        if value is not None:
            return int(value)
    return None


class _ContactRecorder:
    def __init__(self, env):
        self.env = env
        self.views = {}
        self.backend = None
        self.subscription = None
        self.reason = 'post_step_subscription_unavailable'
        self.last_token = None
        self.resetting = False
        self.reset_depth = 0
        self.env_count = int(
            getattr(env, 'num_envs', getattr(_unwrap_simulator(env), 'num_envs', 1))
        )
        self.records = [self._record(0) for _ in range(self.env_count)]

    def on_step(self, dt):
        if self.resetting:
            return
        try:
            dt = _finite_scalar(dt)
            if dt <= 0:
                raise ValueError('Invalid dt')
            token = _step_token(self.env)
            try:
                backend = finger_contact._simulation_view(self.env)
            except Exception:
                backend = None
            backend_changed = (
                backend is not None
                and self.backend is not None
                and self.backend is not backend
            )
            clock_regressed = False
            if token is not None and self.last_token is not None:
                if token == self.last_token and not backend_changed:
                    return
                clock_regressed = token < self.last_token
            if clock_regressed or backend_changed:
                self.reset()
            self.last_token = token
            if backend is None:
                raise RuntimeError('Physics view unavailable')
            self.backend = backend
            carb = importlib.import_module('carb')
            if carb.settings.get_settings().get_as_bool(
                '/physics/disableContactProcessing'
            ):
                raise RuntimeError('Contact processing disabled')
            backend_available = True
        except Exception:
            backend_available = False
            try:
                dt = finger_contact._step_seconds(self.env)
            except Exception:
                self.reason = 'physics_dt_unavailable'
                return
        for env_idx, record in enumerate(self.records):
            try:
                if not backend_available:
                    raise RuntimeError('Backend unavailable')
                rows, centroids = self._read_source(env_idx, dt, backend)
            except Exception:
                rows, centroids = (
                    [
                        _missing_contact(identity, 'contact_backend_unavailable')
                        for identity in FINGER_IDS
                    ],
                    [None] * 4,
                )
            record['t'] += dt
            record['dt'] = dt
            condensed = []
            for row, contact_center in zip(rows, centroids):
                condensed.append(
                    {
                        't': record['t'],
                        'dt': dt,
                        'normal': row['normal_resultant_w_n'],
                        'normal_mag': row['normal_magnitude_n'],
                        'friction': row['friction_resultant_w_n'],
                        'friction_mag': row['friction_magnitude_n'],
                        'active': row['contact_above_threshold'],
                        'centroid': contact_center,
                    }
                )
            if len(record['history']) == WINDOW_STEPS:
                record['dropped'] += 1
            record['history'].append(condensed)
            record['latest'] = rows
        self.reason = None if backend_available else 'contact_backend_unavailable'

    def sample(self, env_idx):
        record = self.records[env_idx]
        history = list(record['history'])
        rows = copy.deepcopy(
            record['latest']
            or [_missing_contact(i, 'no_physics_samples') for i in FINGER_IDS]
        )
        for index, row in enumerate(rows):
            samples = [step[index] for step in history]
            row['statistics'] = _summarize_window(samples)
            row['patch_migration'] = _patch_travel(samples)
        statuses = [row['status'] for row in rows]
        status = (
            'available'
            if all(s == 'available' for s in statuses)
            else 'partial'
            if any(s != 'unavailable' for s in statuses)
            else 'unavailable'
        )
        asymmetry = []
        for index, arm in ((0, 'left_arm'), (2, 'right_arm')):
            asymmetry.append(
                dict(
                    arm_name=arm,
                    **_force_imbalance(
                        rows[index]['normal_magnitude_n'],
                        rows[index + 1]['normal_magnitude_n'],
                    ),
                )
            )
        totals = [
            sum(row['normal_magnitude_n'] for row in rows[i : i + 2])
            if all(row['normal_magnitude_n'] is not None for row in rows[i : i + 2])
            else None
            for i in (0, 2)
        ]
        first = history[0][0] if history else None
        output = {
            'schema': SCHEMA,
            'status': status,
            'reason_code': self.reason if history else 'no_physics_samples',
            'source': 'physx_contact_tensors',
            'frame': 'world',
            'physics_dt_s': record['dt'],
            'epoch': record['epoch'],
            'contact_threshold_n': MIN_CONTACT_FORCE_N,
            'contact_threshold_rule': 'normal_resultant_magnitude >= 1.0',
            'window': {
                'mode': 'rolling_physics_steps',
                'capacity_steps': WINDOW_STEPS,
                'sample_count': len(history),
                'start_s': first['t'] - first['dt'] if first else None,
                'end_s': record['t'] if history else None,
                'duration_s': sum(step[0]['dt'] for step in history),
                'dropped_steps': record['dropped'],
                'coverage_complete': bool(history)
                and record['dropped'] == 0
                and all(r['statistics']['status'] == 'available' for r in rows),
            },
            'fingers': rows,
            'arm_asymmetry': asymmetry,
            'cross_arm_asymmetry': _force_imbalance(*totals),
        }
        return output

    def reset(self, env_ids=None):
        ids = range(self.env_count) if env_ids is None else _to_python(env_ids)
        if isinstance(ids, int):
            ids = [ids]
        reset_indices = set()
        for index in ids:
            index = int(index)
            if 0 <= index < self.env_count:
                self.records[index] = self._record(self.records[index]['epoch'] + 1)
                reset_indices.add(index)
        self.last_token = None
        self.views.clear()
        if len(reset_indices) == self.env_count:
            self.backend = None

    @staticmethod
    def _record(epoch):
        return {
            'epoch': epoch,
            't': 0.0,
            'dt': None,
            'dropped': 0,
            'history': deque(maxlen=WINDOW_STEPS),
            'latest': None,
        }

    def _read_source(self, env_idx, dt, backend):
        rows, centroids = [], []
        rm = self.env.robot_manager
        registration_paths = None
        registration_failed = False
        for identity in FINGER_IDS:
            arm, joint, body = identity
            path = None
            try:
                indices = [
                    i
                    for i, robot in enumerate(rm.robot_list)
                    if getattr(robot, 'arm_name', None) == arm
                ]
                if len(indices) != 1:
                    raise ValueError('Expected one arm')
                articulation = rm.robot_key[indices[0]]
                path = finger_contact._link_path(
                    finger_contact._articulation_path(articulation, env_idx), joint
                )
                if path not in self.views:
                    self.views[path] = None
                    if registration_paths is None and not registration_failed:
                        try:
                            registration_paths = _registered_links(self.env)
                        except Exception:
                            registration_failed = True
                    if registration_paths is not None:
                        self.views[path] = _make_contact_view(
                            backend, path, registration_paths
                        )
                if self.views[path] is None:
                    raise RuntimeError('Contact registration unavailable')
                try:
                    finger_transform = _link_pose(articulation, env_idx, body)
                except Exception:
                    finger_transform = None
                row, contact_center = _capture_contact(
                    self.views[path], dt, identity, finger_transform
                )
            except Exception:
                reason = (
                    'contact_registration_unavailable'
                    if path in self.views and self.views[path] is None
                    else 'finger_contact_unavailable'
                )
                row, contact_center = _missing_contact(identity, reason), None
            rows.append(row)
            centroids.append(contact_center)
        return rows, centroids


def attach(env):
    existing = getattr(env, '_temporal_eef_contact_collector', None)
    if existing is not None:
        return {
            'status': 'available'
            if existing.subscription is not None
            else 'unavailable',
            'reason_code': existing.reason,
        }
    collector = _ContactRecorder(env)
    setattr(env, '_temporal_eef_contact_collector', collector)
    native = _unwrap_simulator(env)
    original_index_reset = getattr(native, '_reset_idx', None)
    original_env_reset = getattr(env, 'reset', None)
    if not callable(original_index_reset) and not callable(original_env_reset):
        collector.reason = 'reset_observer_unavailable'
        return {'status': 'unavailable', 'reason_code': collector.reason}
    try:
        physx = importlib.import_module('omni.physx')
        collector.subscription = (
            physx.get_physx_interface().subscribe_physics_on_step_events(
                collector.on_step, pre_step=False, order=100
            )
        )
        if collector.subscription is None:
            raise RuntimeError('Subscription missing')
    except Exception:
        return {'status': 'unavailable', 'reason_code': collector.reason}

    def observe_reset(original, whole_environment):
        @functools.wraps(original)
        def observed_reset(*args, **kwargs):
            collector.reset_depth += 1
            collector.resetting = True
            try:
                return original(*args, **kwargs)
            finally:
                collector.reset_depth -= 1
                if collector.reset_depth == 0:
                    ids = (
                        None
                        if whole_environment
                        else kwargs.get('env_ids', args[0] if args else None)
                    )
                    collector.reset(ids)
                    collector.resetting = False

        return observed_reset

    if callable(original_env_reset):
        env.reset = observe_reset(original_env_reset, True)
    if callable(original_index_reset):
        native._reset_idx = observe_reset(original_index_reset, False)
    collector.reason = None
    return {'status': 'available', 'reason_code': None}


def sample(env, env_idx=0):
    collector = getattr(env, '_temporal_eef_contact_collector', None)
    if collector is None:
        collector = _ContactRecorder(env)
        collector.reason = 'collector_not_attached'
    if (
        isinstance(env_idx, bool)
        or not isinstance(env_idx, int)
        or not 0 <= env_idx < collector.env_count
    ):
        empty = _ContactRecorder(None)
        output = empty.sample(0)
        output.update(status='unavailable', reason_code='invalid_environment_index')
        return output
    output = collector.sample(env_idx)
    if collector.subscription is None:
        output['reason_code'] = collector.reason
    if not _has_finite_values(output):
        empty = _ContactRecorder(None)
        unknown = empty.sample(0)
        unknown.update(epoch=output['epoch'], reason_code='nonfinite_derived_value')
        return unknown
    return output


def _has_finite_values(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_has_finite_values(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_has_finite_values(v) for v in value)
    return True
