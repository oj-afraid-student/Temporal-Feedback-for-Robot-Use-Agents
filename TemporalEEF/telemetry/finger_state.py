from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

from . import finger_contact
from .sampling import ARMS, availability, find_arm, valid_index


SCHEMA = 'temporal_eef-gripper-v1'
_CALIBRATIONS = {}
SEMANTICS = {
    'joint_position': 'Measured gripper joint coordinates; translation in metres, rotation in radians.',
    'control_coordinate': 'Unclipped actual first joint position mapped through the controller scale/sign, not a physical opening percentage or fingertip gap. Zero is the controller target, which may lie beyond the mechanical limit.',
    'target_error': 'Measured position minus last target; a nonzero error can result from an empty-gripper joint limit and is not proof of grasp.',
    'projected_joint_force': 'PhysX incoming joint force projected along the joint motion axis, including transmitted loads; N for translation, N*m for rotation.',
    'end_effector_wrench': 'Force and torque transmitted by the incoming joint of the named end link, in the child joint frame. Not motor torque, isolated object contact, or an installed hardware wrist sensor.',
    'contact': 'Latest-physics-step world-frame normal contact resultant on each finger, excluding friction. Magnitude >= 1 N is a threshold flag, not proof of grasp or holding stability.',
    'excluded': 'No controller-computed PD torque, object identity, object pose, contact point, or independent grasp-success inference.',
}


def sample(env, env_idx=0):
    readings_by_field = {
        'schema': SCHEMA,
        'status': 'unavailable',
        'env_idx': env_idx,
        'semantics': dict(SEMANTICS),
        'robots': [],
    }
    if not valid_index(env_idx):
        raise ValueError('env_idx must be a nonnegative integer')
    for arm in ARMS:
        try:
            robot_manager = env.robot_manager
            match = find_arm(robot_manager, arm)
            if match is None:
                row = _missing_arm(arm, 'robot_missing_or_ambiguous')
            else:
                index, robot = match
                row = _capture_arm(
                    robot_manager, robot, robot_manager.robot_key[index], env_idx, arm
                )
        except Exception as exc:
            row = _missing_arm(arm, 'robot_sensor_unavailable')
            row['error_type'] = type(exc).__name__
        readings_by_field['robots'].append(row)
    try:
        readings_by_field['contact'] = finger_contact.sample(env, env_idx)
    except Exception as exc:
        readings_by_field['contact'] = finger_contact.unavailable_sample(
            'contact_sensor_unavailable', exc
        )
    readings_by_field['status'] = availability(
        [*readings_by_field['robots'], readings_by_field['contact']]
    )
    return _to_python(readings_by_field)


def install_before_create():
    return finger_contact.install_before_create()


def _to_python(value):
    if type(value).__module__.startswith('omegaconf'):
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Non-finite reading')
        return value
    if isinstance(value, Mapping):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_python(v) for v in value]
    converted = False
    for method in ('detach', 'cpu', 'numpy', 'tolist'):
        if callable(getattr(value, method, None)):
            value = getattr(value, method)()
            converted = True
    if converted:
        return _to_python(value)
    raise TypeError('Unsupported reading type')


def _unavailable(reason, exc=None, **metadata):
    readings_by_field = {
        'status': 'unavailable',
        'value': None,
        'reason_code': reason,
        **metadata,
    }
    if exc is not None:
        readings_by_field['error_type'] = type(exc).__name__
    return readings_by_field


def _read_source(getter, reason, **metadata):
    try:
        value = _to_python(getter())
        if value is None:
            return _unavailable(reason, **metadata)
        return {'status': 'available', 'value': value, **metadata}
    except Exception as exc:
        return _unavailable(reason, exc, **metadata)


def _finite_scalar(value):
    value = _to_python(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('Expected a numeric reading')
    if not math.isfinite(value):
        raise ValueError('Non-finite reading')
    return float(value)


def _numeric_vector(value, length):
    value = _to_python(value)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError('Unexpected reading shape')
    return [_finite_scalar(x) for x in value]


def _summarize_status(readings):
    present = [reading.get('status') == 'available' for reading in readings]
    if not any(present):
        return 'unavailable'
    return 'available' if all(present) else 'partial'


def _missing_arm(arm, reason):
    row = {
        'arm_name': arm,
        'gripper_name': arm.replace('_arm', '_ee'),
        'status': 'unavailable',
        'gripper_joint_names': ['joint7', 'joint8'],
    }
    for key in (
        'gripper_dof_types',
        'measured_joint_position',
        'measured_joint_velocity',
        'previous_control',
        'command_scale',
        'actual_position_in_command_coordinates',
        'commanded_position_in_command_coordinates',
        'measured_minus_target',
        'projected_joint_force',
        'end_effector_wrench',
    ):
        row[key] = _unavailable(reason)
    return row


def _normalize_command(raw, scale, sign):
    raw = _finite_scalar(raw)
    low, high = _numeric_vector(scale, 2)
    if high <= low or sign not in (-1, 1):
        raise ValueError('Invalid controller scale/sign')
    return (raw - low) / (high - low) if sign == 1 else (high - raw) / (high - low)


def _last_command(rm, robot, env_idx):
    entry = rm.control_manager.prev_control[env_idx].get(
        rm.process_name(robot.gripper_name)
    )
    if entry is None:
        return None
    entry = _to_python(entry)
    if not isinstance(entry, dict):
        raise ValueError('Invalid previous control')
    position = _numeric_vector(entry['position'], 2)
    velocity = entry.get('velocity')
    if velocity is not None:
        velocity = _to_python(velocity)
        velocity = (
            [_finite_scalar(velocity)] * 2
            if isinstance(velocity, (int, float))
            else _numeric_vector(velocity, 2)
        )
    return {'position': position, 'velocity': velocity}


def _joint_types(view, env_idx, indices):
    all_types = _to_python(view.get_dof_types()[env_idx])
    types = [all_types[i] for i in indices]
    if any(isinstance(t, bool) or t != 1 for t in types):
        raise ValueError('X5 fingers must be prismatic')
    return types


def _joint_wrench(art, view, env_idx, body):
    joint_names = list(art.body_names)
    if joint_names.count(body) != 1:
        raise ValueError('Unique end link not found')
    values = view.get_link_incoming_joint_force()[env_idx]
    if len(values) != len(joint_names):
        raise ValueError('Body and wrench counts differ')
    return _numeric_vector(values[joint_names.index(body)], 6)


def _gripper_geometry(robot, names, q):
    unknown = {
        'status': 'unavailable',
        'reason_code': 'gripper_geometry_unavailable',
        'joint_names': list(names),
        'joint_positions_m': None,
        'joint_limits_m': None,
        'joint_position_from_lower_m': None,
        'joint_limit_fractions': None,
        'joint_position_within_limits': None,
        'opening_travel_from_joint_zero_m': None,
        'opening_travel_status': 'unavailable',
        'gap_m': None,
        'gap_status': 'unknown',
        'usd_consistency': 'unverified',
    }
    try:
        from .finger_geometry import calibration_from_urdf, aperture_from_positions

        path = Path(robot.urdf_path)
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, tuple(names))
        calibration = _CALIBRATIONS.get(key)
        if calibration is None:
            calibration = calibration_from_urdf(path, names)
            _CALIBRATIONS[key] = calibration
        if calibration.get('status') != 'available':
            return unknown
        return _to_python(aperture_from_positions(q, calibration))
    except Exception as exc:
        return {**unknown, 'error_type': type(exc).__name__}


def _projected_forces(view, env_idx, indices):
    forces = view.get_dof_projected_joint_forces()[env_idx]
    return [_finite_scalar(forces[i]) for i in indices]


def _capture_arm(rm, robot, art, env_idx, arm):
    result = _missing_arm(arm, 'reading_unavailable')
    indices, names = _finger_joints(robot, art)
    result['gripper_joint_names'] = list(names)
    view = getattr(art, 'root_physx_view', None)
    pos_units, force_units = _read_motion(result, art, view, env_idx, indices)
    q = result['measured_joint_position']
    _compare_command(result, rm, robot, env_idx, q, pos_units)
    _read_loads(result, robot, art, view, env_idx, indices, force_units)
    result['gripper_geometry'] = _gripper_geometry(robot, names, q['value'])
    result['status'] = _arm_status(result)
    return result


def _finger_joints(robot, art):
    indices = [_finite_scalar(x) for x in _to_python(robot.gripper_joint_indices)]
    if (
        len(indices) != 2
        or any(i < 0 or int(i) != i for i in indices)
        or indices[0] == indices[1]
    ):
        raise ValueError('Expected two distinct gripper indices')
    indices = [int(i) for i in indices]
    names = [art.joint_names[i] for i in indices]
    if names != ['joint7', 'joint8']:
        raise ValueError('Finger contact sensing supports X5 joint7/joint8')
    return indices, names


def _read_motion(result, art, view, env_idx, indices):
    types = _read_source(
        lambda: _joint_types(view, env_idx, indices), 'gripper_dof_types_unavailable'
    )
    result['gripper_dof_types'] = types
    pos_units = (
        ['m' if t == 1 else 'rad' for t in types['value']]
        if types['status'] == 'available'
        else None
    )
    vel_units = (
        ['m/s' if t == 1 else 'rad/s' for t in types['value']] if pos_units else None
    )
    force_units = (
        ['N' if t == 1 else 'N*m' for t in types['value']] if pos_units else None
    )
    q = _read_source(
        lambda: [_finite_scalar(art.data.joint_pos[env_idx][i]) for i in indices],
        'gripper_position_unavailable',
        units=pos_units,
    )
    qd = _read_source(
        lambda: [_finite_scalar(art.data.joint_vel[env_idx][i]) for i in indices],
        'gripper_velocity_unavailable',
        units=vel_units,
    )
    result.update(measured_joint_position=q, measured_joint_velocity=qd)
    if types['status'] != 'available':
        result['measured_joint_position'] = _unavailable('gripper_units_unverified')
        result['measured_joint_velocity'] = _unavailable(
            'gripper_units_unverified'
        )
    return pos_units, force_units


def _compare_command(result, rm, robot, env_idx, q, pos_units):
    previous = _read_source(
        lambda: _last_command(rm, robot, env_idx), 'previous_control_unavailable'
    )
    result['previous_control'] = previous
    scale = _read_source(
        lambda: _numeric_vector(robot.gripper_scale, 2),
        'controller_scale_unavailable',
        units=pos_units[0] if pos_units else None,
    )
    sign_reading = _read_source(
        lambda: _finite_scalar(_to_python(robot.gripper_move)['sign']),
        'controller_sign_unavailable',
    )
    scale['sign'] = sign_reading['value']
    if (
        sign_reading['status'] != 'available'
        or scale['sign'] not in (-1, 1)
        or (scale['value'] is not None and scale['value'][1] <= scale['value'][0])
    ):
        scale = _unavailable('controller_scale_or_sign_invalid')
    result['command_scale'] = scale
    if scale['status'] == 'available' and sign_reading['status'] == 'available':
        if q['status'] == 'available':
            result['actual_position_in_command_coordinates'] = _read_source(
                lambda: _normalize_command(q['value'][0], scale['value'], scale['sign']),
                'actual_control_coordinate_unavailable',
            )
        if previous['status'] == 'available':
            result['commanded_position_in_command_coordinates'] = _read_source(
                lambda: _normalize_command(
                    previous['value']['position'][0], scale['value'], scale['sign']
                ),
                'commanded_control_coordinate_unavailable',
            )
    if q['status'] == previous['status'] == 'available':
        result['measured_minus_target'] = _read_source(
            lambda: [a - b for a, b in zip(q['value'], previous['value']['position'])],
            'target_difference_unavailable',
            units=pos_units,
        )


def _read_loads(result, robot, art, view, env_idx, indices, force_units):
    result['projected_joint_force'] = _read_source(
        lambda: _projected_forces(view, env_idx, indices),
        'projected_joint_force_unavailable',
        units=force_units,
    )
    if result['gripper_dof_types']['status'] != 'available':
        result['projected_joint_force'] = _unavailable('gripper_units_unverified')
    body = getattr(robot, 'ee_link_name', None)
    if body == 'link6':
        result['end_effector_wrench'] = _read_source(
            lambda: _joint_wrench(art, view, env_idx, body),
            'end_link_wrench_unavailable',
            body_name='link6',
            frame='child_joint',
            force_unit='N',
            torque_unit='N*m',
        )


def _arm_status(result):
    return _summarize_status(
        [
            result[k]
            for k in (
                'gripper_dof_types',
                'measured_joint_position',
                'measured_joint_velocity',
                'previous_control',
                'actual_position_in_command_coordinates',
                'projected_joint_force',
                'end_effector_wrench',
            )
        ]
    )
