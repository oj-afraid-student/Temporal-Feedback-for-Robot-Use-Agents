from __future__ import annotations

import functools
import importlib
import math

from .sampling import ARMS, availability, find_arm, valid_index


MIN_CONTACT_FORCE_N = 1.0
_STATE = {
    'configured': False,
    'spawn_calls': 0,
    'activations': {},
    'views': {},
    'errors': [],
    'contact_processing_enabled': False,
}


def sample(env, env_idx=0):
    sample_data = unavailable_sample('contact_reporting_unavailable')
    rows = {(row['arm_name'], row['joint_name']): row for row in sample_data['fingers']}
    if not valid_index(env_idx):
        sample_data['reason_code'] = 'invalid_environment_index'
        return sample_data
    if not _STATE['configured']:
        sample_data['reason_code'] = 'contact_reporting_not_installed'
        return sample_data
    try:
        import carb

        if carb.settings.get_settings().get_as_bool(
            '/physics/disableContactProcessing'
        ):
            raise RuntimeError('Contact processing disabled')
        step_seconds, physics_view = _step_seconds(env), _simulation_view(env)
        sample_data['physics_dt'] = step_seconds
    except Exception as exc:
        sample_data.update(_failure_record('contact_backend_unavailable', exc))
        return sample_data
    robot_manager = env.robot_manager
    for arm in ARMS:
        match = find_arm(robot_manager, arm)
        for joint in ('joint7', 'joint8'):
            row = rows[(arm, joint)]
            try:
                if match is None:
                    raise RuntimeError('Exactly one robot is required per arm')
                articulation = robot_manager.robot_key[match[0]]
                path = _link_path(_articulation_path(articulation, env_idx), joint)
                activation = _STATE['activations'][path]
                row['body_name'] = activation['body_name']
                view = _contact_view(physics_view, path)
                row.update(_force_reading(view, step_seconds))
            except Exception as exc:
                row.update(_failure_record('finger_contact_unavailable', exc))
    sample_data['status'] = availability(sample_data['fingers'])
    if sample_data['status'] != 'unavailable':
        sample_data.pop('reason_code', None)
    return sample_data


def _contact_view(physics_view, path):
    cached = _STATE['views'].get(path)
    if cached is None or cached[0] is not physics_view:
        cached = (physics_view, physics_view.create_rigid_contact_view(path))
        _STATE['views'][path] = cached
    return cached[1]


def _force_reading(view, step_seconds):
    vector = _contact_force(view, step_seconds)
    magnitude = math.hypot(*vector)
    if not math.isfinite(magnitude):
        raise ValueError('Non-finite contact resultant')
    return {
        'status': 'available',
        'normal_force_w': vector,
        'resultant_magnitude': magnitude,
        'contact_above_threshold': magnitude >= MIN_CONTACT_FORCE_N,
    }


def clear():
    _STATE['activations'].clear()
    _STATE['views'].clear()
    _STATE['errors'].clear()
    _STATE.update(configured=False, spawn_calls=0, contact_processing_enabled=False)


def install_before_create():
    if _STATE['configured']:
        return _summarize_status()
    try:
        module = importlib.import_module('env.robot_manager.robot_config.x5')
        original_factory = module.get_robot_config
    except Exception as exc:
        return _failure_record('x5_factory_unavailable', exc)

    @functools.wraps(original_factory)
    def factory(*args, **kwargs):
        cfg = original_factory(*args, **kwargs)
        original_spawn = cfg.spawn.func

        @functools.wraps(original_spawn)
        def spawn(*spawn_args, **spawn_kwargs):
            finger_prim = original_spawn(*spawn_args, **spawn_kwargs)
            _STATE['spawn_calls'] += 1
            try:
                if finger_prim is None or not hasattr(finger_prim, 'GetStage'):
                    raise RuntimeError('X5 spawn did not return its root prim')
                _enable_reporting(finger_prim)
            except Exception as exc:
                _STATE['errors'].append(
                    _failure_record('contact_report_activation_failed', exc)
                )
            return finger_prim

        cfg.spawn.func = spawn
        return cfg

    module.get_robot_config = factory
    _STATE['configured'] = True
    return _summarize_status()


def unavailable_sample(reason, exc=None):
    sample_data = {
        'status': 'unavailable',
        'frame': 'world',
        'units': 'N',
        'sample_window': 'latest_physics_step',
        'physics_dt': None,
        'contact_threshold_n': MIN_CONTACT_FORCE_N,
        'contact_threshold_rule': 'resultant_magnitude >= 1.0',
        'quantity': 'normal contact resultant on finger; friction excluded',
        'interpretation': 'Threshold flag is not proof of grasp, object identity, or holding stability.',
        'fingers': [
            _empty_finger(arm, joint, body)
            for arm in ARMS
            for joint, body in (('joint7', 'link7'), ('joint8', 'link8'))
        ],
    }
    sample_data.update(_failure_record(reason, exc))
    return sample_data


def _empty_finger(arm, joint, body):
    return dict(
        arm_name=arm, joint_name=joint, body_name=body,
        status='unavailable', normal_force_w=None,
        resultant_magnitude=None, contact_above_threshold=None,
    )


def _failure_record(reason, exc=None):
    sample_data = {'status': 'unavailable', 'reason_code': reason}
    if exc is not None:
        sample_data['error_type'] = type(exc).__name__
    return sample_data


def _summarize_status():
    return {
        'status': 'available' if _STATE['configured'] else 'unavailable',
        'configured': _STATE['configured'],
        'spawn_calls': _STATE['spawn_calls'],
        'report_body_count': len(_STATE['activations']),
        'contact_processing_enabled': _STATE['contact_processing_enabled'],
        'errors': list(_STATE['errors']),
    }


def _finger_links(root):
    from pxr import Usd, UsdPhysics

    stage = root.GetStage()
    descendants = list(Usd.PrimRange(root))
    found = {}
    for finger_prim in descendants:
        name = finger_prim.GetName()
        if name in ('joint7', 'joint8') and finger_prim.IsA(UsdPhysics.Joint):
            targets = UsdPhysics.Joint(finger_prim).GetBody1Rel().GetTargets()
            if len(targets) != 1:
                continue
            body = stage.GetPrimAtPath(targets[0])
            if body and body.HasAPI(UsdPhysics.RigidBodyAPI):
                found[name] = body
    for joint, link in (('joint7', 'link7'), ('joint8', 'link8')):
        if joint not in found:
            matches = [
                p
                for p in descendants
                if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(matches) == 1:
                found[joint] = matches[0]
    return found


def _enable_reporting(root):
    from pxr import PhysxSchema
    import carb

    found = _finger_links(root)
    if set(found) != {'joint7', 'joint8'} or any(
        finger_prim.GetName() != 'link' + joint[-1]
        for joint, finger_prim in found.items()
    ):
        raise RuntimeError('Both named X5 finger rigid bodies are required')
    settings = carb.settings.get_settings()
    settings.set_bool('/physics/disableContactProcessing', False)
    _STATE['contact_processing_enabled'] = not settings.get_as_bool(
        '/physics/disableContactProcessing'
    )
    if not _STATE['contact_processing_enabled']:
        raise RuntimeError('Contact processing could not be enabled')
    for joint, finger_prim in found.items():
        path = str(finger_prim.GetPath())
        api = PhysxSchema.PhysxContactReportAPI.Apply(finger_prim)
        api.CreateThresholdAttr().Set(0.0)
        _STATE['activations'][path] = {
            'joint_name': joint,
            'body_name': finger_prim.GetName(),
            'root_path': str(root.GetPath()),
        }


def _step_seconds(env):
    sim = getattr(env, 'sim', None)
    candidates = (
        lambda: sim.get_physics_dt(),
        lambda: sim.physics_dt,
        lambda: sim.sim.get_physics_dt(),
        lambda: env.physics_dt,
    )
    for getter in candidates:
        try:
            dt = float(getter())
        except (AttributeError, TypeError):
            continue
        if math.isfinite(dt) and dt > 0:
            return dt
        raise ValueError('Invalid physics dt')
    raise RuntimeError('Physics dt unavailable; control dt is not a substitute')


def _simulation_view(env):
    try:
        from isaacsim.core.simulation_manager import SimulationManager

        physics_view = SimulationManager.get_physics_sim_view()
        if physics_view is not None:
            return physics_view
    except (ImportError, AttributeError):
        pass
    for articulation in getattr(env.robot_manager, 'robot_key', []):
        physics_view = getattr(articulation, '_physics_sim_view', None)
        if physics_view is not None:
            return physics_view
    raise RuntimeError('Initialized physics view unavailable')


def _articulation_path(art, env_idx):
    expression = str(getattr(getattr(art, 'cfg', None), 'prim_path', ''))
    path = expression.replace('env_.*', 'env_' + str(env_idx))
    if path and not any(char in path for char in '*[]{}()+?|\\'):
        if expression != path or env_idx == 0:
            return path
    physics_view = getattr(art, 'root_physx_view', None)
    link_paths = getattr(physics_view, 'prim_paths', None)
    if link_paths is not None:
        path = str(link_paths[env_idx])
        roots = {
            row['root_path']
            for row in _STATE['activations'].values()
            if path == row['root_path'] or path.startswith(row['root_path'] + '/')
        }
        if len(roots) == 1:
            return roots.pop()
    raise ValueError('Exact activated robot root path unavailable')


def _link_path(root, joint):
    matches = [
        path
        for path, row in _STATE['activations'].items()
        if row['root_path'] == root and row['joint_name'] == joint
    ]
    if len(matches) != 1:
        raise RuntimeError('No unique pre-physics contact report activation')
    return matches[0]


def _contact_force(view, dt):
    values = view.get_net_contact_forces(dt=dt)
    for method in ('clone', 'detach', 'cpu', 'numpy', 'tolist'):
        if callable(getattr(values, method, None)):
            values = getattr(values, method)()
    if len(values) != 1 or len(values[0]) != 3:
        raise ValueError('Expected one exact finger and one force vector')
    vector = [float(x) for x in values[0]]
    if not all(math.isfinite(x) for x in vector):
        raise ValueError('Non-finite contact force')
    return vector
