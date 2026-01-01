from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np

from . import robot_geometry

from .chain import (
    TCP_OFFSET_M, _as_array, transform_from_pose, tcp_transform, shift_twist,
    load_robot_chain, forward_kinematics, normalized_singularity, wrench_axes,
)
from .sampling import ARMS, availability, find_arm, valid_index

SCHEMA = 'temporal_eef-kinematics-v1'


def sample(env, env_idx=0, history=None):
    if not valid_index(env_idx):
        raise ValueError('env_idx must be a nonnegative integer')
    try:
        time_s = _simulation_time(env)
    except Exception:
        time_s = None
    output = {
        'schema': SCHEMA,
        'status': 'unavailable',
        'sample_time_s': time_s,
        'robots': [],
        'bimanual_relative_pose': unavailable('both_tcp_poses_required'),
    }
    output['robots'] = [
        _sample_side(env, arm, env_idx, time_s, history) for arm in ARMS
    ]
    a, b = output['robots']
    if a['frames']['status'] == b['frames']['status'] == 'available':
        left = _as_array(a['frames']['value']['T_env_from_tcp'], (4, 4))
        right = _as_array(b['frames']['value']['T_env_from_tcp'], (4, 4))
        try:
            relative = _as_array(np.linalg.inv(left) @ right, (4, 4))
            distance = float(np.linalg.norm(relative[:3, 3]))
            if not np.isfinite(distance):
                raise ValueError('nonfinite relative distance')
            output['bimanual_relative_pose'] = available(
                {
                    'T_left_tcp_from_right_tcp': relative.tolist(),
                    'tcp_distance_m': distance,
                },
                'measured_robot_tcp_transforms',
                'left_tcp',
                'm,rotation_matrix',
            )
        except Exception:
            output['bimanual_relative_pose'] = unavailable(
                'relative_transform_unavailable'
            )
    output['status'] = availability(output['robots'])
    return output


def _sample_side(env, arm, env_idx, time_s, history):
    try:
        manager = env.robot_manager
        match = find_arm(manager, arm)
        if match is not None:
            index, robot = match
            return _capture_arm(env, robot, manager.robot_key[index], env_idx, time_s, history)
    except Exception:
        return _missing_kinematics(arm)
    return _missing_kinematics(arm)


def unavailable(reason, source='robot_self'):
    return {
        'status': 'unavailable',
        'value': None,
        'reason_code': reason,
        'source': source,
    }


def available(value, source, frame=None, units=None):
    output = {'status': 'available', 'value': value, 'source': source}
    if frame is not None:
        output['frame'] = frame
    if units is not None:
        output['units'] = units
    return output


def _read_source(func, reason, source, frame=None, units=None):
    try:
        return available(func(), source, frame, units)
    except Exception:
        return unavailable(reason, source)


def _simulation_time(env):
    simulator = env.sim
    simulator = getattr(simulator, 'unwrapped', simulator)
    steps, elapsed_seconds = simulator._sim_step_counter, float(simulator.physics_dt)
    if (
        isinstance(steps, bool)
        or int(steps) != steps
        or steps < 0
        or not np.isfinite(elapsed_seconds)
        or elapsed_seconds <= 0
    ):
        raise ValueError('simulation clock unavailable')
    stamp = float(steps) * elapsed_seconds
    if not np.isfinite(stamp):
        raise ValueError('nonfinite simulation time')
    return stamp


def _estimate_acceleration(history, key, time_s, twist):
    source = 'finite_difference_of_measured_tcp_twist'
    if history is None or time_s is None:
        return unavailable('simulation_time_or_history_unavailable', source)
    old = history.get(key)
    current = {'time': time_s, 'twist': twist.tolist()}
    if old is not None and time_s == old['time']:
        return old.get('acceleration', unavailable('no_positive_time_interval', source))
    output = unavailable('first_sample_or_clock_reset', source)
    if old is not None and time_s > old['time']:
        interval = time_s - old['time']
        value = ((twist - _as_array(old['twist'], (6,))) / interval).tolist()
        output = available(
            {
                'linear_m_s2': value[:3],
                'angular_rad_s2': value[3:],
                'interval_s': interval,
                'kind': 'interval_average',
            },
            source,
            'env',
            'm/s^2,rad/s^2',
        )
    current['acceleration'] = output
    history[key] = current
    return output


def _missing_kinematics(arm):
    return {
        'arm_name': arm,
        'status': 'unavailable',
        **{
            name: unavailable('robot_state_unavailable')
            for name in (
                'joints',
                'frames',
                'fk_validation',
                'tcp_twist',
                'tcp_acceleration',
                'jacobian',
                'singularity',
                'tool_geometry',
                'wrist_wrench_axes',
            )
        },
    }


class _Frames(NamedTuple):
    transforms: dict
    tool_pose: np.ndarray
    poses: np.ndarray
    body_names: list


def _capture_arm(env, robot, art, env_idx, time_s, history):
    row = _missing_kinematics(robot.arm_name)
    joint_chain, angles, bounds = _measure_joints(row, robot, art, env_idx)
    frames = _measure_frames(row, env, robot, art, env_idx)
    _validate_chain(row, joint_chain, angles, bounds, frames)
    body_index = frames.body_names.index(robot.ee_link_name)
    _measure_motion(row, env, robot, art, env_idx, body_index, frames, time_s, history)
    row['tool_geometry'] = robot_geometry.sample(robot, art, env_idx, frames.transforms)
    _measure_wrist(row, robot, art, env_idx, body_index, frames.transforms)
    return _finalize_arm(row)


def _measure_joints(row, robot, art, env_idx):
    names = list(art.joint_names)
    indices = [int(i) for i in robot.arm_joint_indices]
    arm_names = [names[i] for i in indices]
    q = _as_array(art.data.joint_pos[env_idx])
    if any(i < 0 or i >= len(q) for i in indices) or len(set(indices)) != len(indices):
        raise ValueError('invalid arm indices')
    joint_chain = load_robot_chain(robot.urdf_path, robot.ee_link_name)
    joints = [j for j in joint_chain['joints'] if j['kind'] != 'fixed']
    if [j['name'] for j in joints] != arm_names or any(
        j['kind'] not in ('revolute', 'continuous') for j in joints
    ):
        raise ValueError('unsupported arm chain')
    try:
        bounds = _as_array(art.data.joint_pos_limits[env_idx])[indices]
        limits_source = 'measured_articulation_joint_pos_limits'
    except AttributeError:
        bounds = np.asarray([j['bounds'] for j in joints], dtype=float)
        limits_source = 'robot_urdf_limits_unverified_in_simulator'
    if (
        bounds.shape != (len(indices), 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 1] <= bounds[:, 0])
    ):
        raise ValueError('arm limits unavailable')
    arm_positions = q[indices]
    try:
        joint_rates = _as_array(art.data.joint_vel[env_idx], q.shape)[indices].tolist()
    except Exception:
        joint_rates = None
    try:
        joint_speed_limits = _as_array(art.data.joint_vel_limits[env_idx], q.shape)[indices]
        if np.any(joint_speed_limits <= 0):
            raise ValueError('invalid velocity limits')
        velocity_margin = (
            (joint_speed_limits - np.abs(joint_rates)).tolist()
            if joint_rates is not None
            else None
        )
        joint_speed_limits = joint_speed_limits.tolist()
    except Exception:
        joint_speed_limits, velocity_margin = None, None
    lower_margin, upper_margin = (
        arm_positions - bounds[:, 0],
        bounds[:, 1] - arm_positions,
    )
    row['joints'] = available(
        {
            'names': arm_names,
            'position_rad': arm_positions.tolist(),
            'velocity_rad_s': joint_rates,
            'velocity_status': 'available'
            if joint_rates is not None
            else 'unavailable',
            'limits_rad': bounds.tolist(),
            'limits_source': limits_source,
            'velocity_limits_rad_s': joint_speed_limits,
            'velocity_margin_rad_s': velocity_margin,
            'velocity_limits_source': 'articulation_joint_vel_limits'
            if joint_speed_limits is not None
            else 'unavailable',
            'lower_margin_rad': lower_margin.tolist(),
            'upper_margin_rad': upper_margin.tolist(),
            'nearest_margin_rad': np.minimum(lower_margin, upper_margin).tolist(),
            'limit_fraction_unclipped': (
                lower_margin / (bounds[:, 1] - bounds[:, 0])
            ).tolist(),
        },
        'measured_joint_state_and_robot_urdf',
        units='rad,rad/s',
    )
    return joint_chain, (names, q), bounds


def _measure_frames(row, env, robot, art, env_idx):
    origin = _as_array(env.robot_manager.scene.env_origins[env_idx], (3,))
    body_names = list(art.body_names)
    poses = _as_array(art.data.body_link_pose_w[env_idx], (len(body_names), 7))
    transforms = {
        name: transform_from_pose(pose, origin) for name, pose in zip(body_names, poses)
    }
    tool_pose = tcp_transform(transforms[robot.ee_link_name])
    row['frames'] = available(
        {
            'links': [
                {'body_name': name, 'T_env_from_body': transforms[name].tolist()}
                for name in body_names
            ],
            'T_env_from_tcp': tool_pose.tolist(),
            'tcp_offset_link6_m': [TCP_OFFSET_M, 0.0, 0.0],
        },
        'measured_robot_body_link_pose',
        'env',
        'm,rotation_matrix',
    )
    return _Frames(transforms, tool_pose, poses, body_names)


def _validate_chain(row, joint_chain, angles, bounds, frames):
    transforms, tool_pose = frames.transforms, frames.tool_pose
    forward_solution, computed_tcp, jacobian, jacobian_names = forward_kinematics(
        joint_chain, dict(zip(*angles)), transforms[joint_chain['root_link']]
    )
    errors = [
        np.max(np.abs(t - transforms[name]))
        for name, t in forward_solution.items()
        if name in transforms
    ]
    max_error = float(max(errors))
    matched = max_error <= 1e-4 and np.max(np.abs(computed_tcp - tool_pose)) <= 1e-4
    row['fk_validation'] = available(
        {
            'matches_measured_links': bool(matched),
            'max_transform_abs_error': max_error,
            'tolerance': 1e-4,
        },
        'robot_urdf_vs_measured_body_link_poses',
    )
    if matched:
        row['jacobian'] = available(
            {
                'matrix': jacobian.tolist(),
                'joint_names': jacobian_names,
                'rows': ['vx', 'vy', 'vz', 'wx', 'wy', 'wz'],
                'point': 'grasp_point',
            },
            'urdf_geometric_jacobian_validated_by_fk',
            'env',
            'm/rad,rad/rad',
        )
        row['singularity'] = available(
            normalized_singularity(jacobian, bounds[:, 1] - bounds[:, 0]),
            'normalized_urdf_jacobian_svd',
            units='dimensionless',
        )
    else:
        row['jacobian'] = unavailable('urdf_usd_fk_mismatch')
        row['singularity'] = unavailable('urdf_usd_fk_mismatch')


def _measure_motion(row, env, robot, art, env_idx, body_index, frames, time_s, history):
    transforms, tool_pose, poses, _ = frames
    try:
        try:
            link_twist = _as_array(art.data.body_link_vel_w[env_idx][body_index], (6,))
            velocity_source = 'measured_body_link_vel_w'
        except (AttributeError, NotImplementedError):
            com_twist = _as_array(art.data.body_com_vel_w[env_idx][body_index], (6,))
            com_pose = _as_array(art.data.body_com_pose_w[env_idx][body_index], (7,))
            link_twist = shift_twist(com_twist, poses[body_index, :3] - com_pose[:3])
            velocity_source = 'measured_body_com_vel_w_shifted_to_link_origin'
        offset = tool_pose[:3, 3] - transforms[robot.ee_link_name][:3, 3]
        twist = shift_twist(link_twist, offset)
        row['tcp_twist'] = available(
            {
                'linear_m_s': twist[:3].tolist(),
                'angular_rad_s': twist[3:].tolist(),
                'point': 'grasp_point',
                'formula': 'v_tcp=v_link+omega_cross_R_link*[0.1501,0,0]',
            },
            velocity_source,
            'env',
            'm/s,rad/s',
        )
        row['tcp_acceleration'] = _estimate_acceleration(
            history, (id(env), env_idx, robot.arm_name), time_s, twist
        )
    except Exception:
        row['tcp_twist'] = unavailable('measured_velocity_unavailable')


def _measure_wrist(row, robot, art, env_idx, body_index, transforms):
    try:
        joint_transform = robot_geometry.incoming_joint_frame(
            art, env_idx, robot.ee_link_name
        )
        raw_wrench = art.root_physx_view.get_link_incoming_joint_force()[env_idx][
            body_index
        ]
        row['wrist_wrench_axes'] = available(
            wrench_axes(raw_wrench, transforms[robot.ee_link_name], joint_transform),
            'incoming_joint_wrench_with_self_usd_joint_frame',
            'env_and_link6_axes',
            'N,N*m',
        )
    except Exception:
        row['wrist_wrench_axes'] = unavailable(
            'incoming_joint_frame_or_wrench_unverified'
        )


def _finalize_arm(row):
    statuses = [
        value['status']
        for key, value in row.items()
        if isinstance(value, dict) and 'status' in value
    ]
    row['status'] = (
        'available'
        if all(s == 'available' for s in statuses)
        else 'partial'
        if any(s == 'available' for s in statuses)
        else 'unavailable'
    )
    json.dumps(row, allow_nan=False)
    return row
