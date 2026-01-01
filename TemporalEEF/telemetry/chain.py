from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import robot_geometry

TCP_OFFSET_M = 0.1501
CHARACTERISTIC_LENGTH_M = 0.5
_CHAIN_CACHE = {}


def forward_kinematics(chain, q, root_transform):
    transform = _as_array(root_transform, (4, 4)).copy()
    frames = {chain['root_link']: transform.copy()}
    contributions, names = [], []
    for joint in chain['joints']:
        transform = transform @ joint['origin']
        kind = joint['kind']
        if kind != 'fixed':
            angle = float(q[joint['name']])
            if not np.isfinite(angle):
                raise ValueError('nonfinite joint')
            names.append(joint['name'])
            axis = transform[:3, :3] @ joint['axis']
            contributions.append((axis, transform[:3, 3].copy(), kind))
            transform = transform @ _joint_motion(kind, joint['axis'], angle)
        frames[joint['child']] = transform.copy()
    tool_pose = tcp_transform(transform)
    return frames, tool_pose, _jacobian(contributions, tool_pose), names


def _joint_motion(kind, axis, displacement):
    motion = np.eye(4)
    if kind == 'prismatic':
        motion[:3, 3] = axis * displacement
    else:
        motion[:3, :3] = _rotation_from_axis(axis, displacement)
    return motion


def _jacobian(contributions, tool_pose):
    columns = []
    for axis, origin, kind in contributions:
        if kind == 'prismatic':
            columns.append(np.r_[axis, [0.0, 0.0, 0.0]])
        else:
            linear = np.cross(axis, tool_pose[:3, 3] - origin)
            columns.append(np.r_[linear, axis])
    return np.asarray(columns).T


def normalized_singularity(jacobian, joint_ranges):
    jacobian_matrix = _as_array(jacobian)
    ranges = _as_array(joint_ranges)
    if (
        jacobian_matrix.ndim != 2
        or jacobian_matrix.shape[0] != 6
        or ranges.shape != (jacobian_matrix.shape[1],)
        or np.any(ranges <= 0)
    ):
        raise ValueError('invalid Jacobian normalization')
    scaled = jacobian_matrix * ranges[None, :]
    scaled[:3] /= CHARACTERISTIC_LENGTH_M
    values = np.linalg.svd(scaled, compute_uv=False)
    low = float(values[-1]) if len(values) == 6 else 0.0
    high = float(values[0]) if len(values) else 0.0
    score = max(0.0, min(1.0, low / high)) if high > 1e-12 else 0.0
    return {
        'inverse_condition': score,
        'singular_values': values.tolist(),
        'characteristic_length_m': CHARACTERISTIC_LENGTH_M,
        'normalization': 'diag(1/L,1/L,1/L,1,1,1) J diag(joint_upper-joint_lower)',
        'meaning': '0 singular or deficient for 6D TCP control; 1 isotropic under this normalization; not reachability',
    }


def load_robot_chain(path, target='link6'):
    path = Path(path)
    file_info = path.stat()
    key = (str(path), file_info.st_mtime_ns, file_info.st_size, target)
    if key in _CHAIN_CACHE:
        return _CHAIN_CACHE[key]
    by_child = _index_joints(ET.parse(path).getroot())
    output = _trace_chain(by_child, target)
    _CHAIN_CACHE[key] = output
    return output


def _index_joints(root):
    if root.tag != 'robot':
        raise ValueError('not a robot URDF')
    by_child = {}
    for joint in root.findall('joint'):
        parent, child = (
            joint.find('parent').get('link'),
            joint.find('child').get('link'),
        )
        kind = joint.get('type')
        if child in by_child or kind not in (
            'fixed',
            'revolute',
            'continuous',
            'prismatic',
        ):
            raise ValueError('unsupported robot chain')
        axis = _xyz(joint.find('axis'), 'xyz', '1 0 0')
        if np.linalg.norm(axis) < 1e-10:
            raise ValueError('zero axis')
        axis /= np.linalg.norm(axis)
        limit = joint.find('limit')
        bounds = None
        if kind in ('revolute', 'prismatic') and limit is not None:
            bounds = _as_array(
                [float(limit.get('lower')), float(limit.get('upper'))], (2,)
            )
            if bounds[1] <= bounds[0]:
                raise ValueError('invalid joint bounds')
        by_child[child] = {
            'name': joint.get('name'),
            'parent': parent,
            'child': child,
            'kind': kind,
            'origin': _joint_origin(joint.find('origin')),
            'axis': axis,
            'bounds': bounds,
        }
    return by_child


def _trace_chain(by_child, target):
    joint_chain, current, seen = [], target, set()
    while current in by_child:
        if current in seen:
            raise ValueError('URDF cycle')
        seen.add(current)
        joint = by_child[current]
        joint_chain.append(joint)
        current = joint['parent']
    joint_chain.reverse()
    if not joint_chain:
        raise ValueError('missing robot chain')
    return {'root_link': current, 'joints': joint_chain}


def _rigid_transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def transform_from_pose(pose, env_origin=None):
    coordinates = _as_array(pose, (7,))
    rotation = _quat_rotation(coordinates[3:])
    output = _rigid_transform(rotation, coordinates[:3])
    if env_origin is not None:
        output[:3, 3] -= _as_array(env_origin, (3,))
    return output


def tcp_transform(link_transform):
    output = _as_array(link_transform, (4, 4)).copy()
    output[:3, 3] += output[:3, :3] @ np.array([TCP_OFFSET_M, 0.0, 0.0])
    return output


def shift_twist(twist, displacement):
    shifted = _as_array(twist, (6,)).copy()
    angular = shifted[3:]
    offset = _as_array(displacement, (3,))
    shifted[:3] += np.cross(angular, offset)
    return shifted


def _rotate_wrench(transform, force, torque):
    rotation = transform[:3, :3]
    return rotation @ force, rotation @ torque


def wrench_axes(raw, T_env_from_link, T_link_from_joint):
    raw = _as_array(raw, (6,))
    link, local = _as_array(T_env_from_link, (4, 4)), _as_array(T_link_from_joint, (4, 4))
    joint = link @ local
    force_tool, torque_tool = _rotate_wrench(local, raw[:3], raw[3:])
    force_env, torque_env = _rotate_wrench(link, force_tool, torque_tool)
    return {
        'force_env_n': force_env.tolist(),
        'torque_env_nm': torque_env.tolist(),
        'force_tool_n': force_tool.tolist(),
        'torque_tool_nm': torque_tool.tolist(),
        'joint_anchor_env_m': joint[:3, 3].tolist(),
        'T_link6_from_child_joint': local.tolist(),
        'force_along_approach_n': float(force_tool[0]),
        'force_along_closing_axis_n': float(force_tool[1]),
        'torque_about_approach_nm': float(torque_tool[0]),
        'torque_about_closing_axis_nm': float(torque_tool[1]),
        'approach_axis_link6': [1.0, 0.0, 0.0],
        'closing_axis_link6': [0.0, 1.0, 0.0],
        'torque_reference': 'incoming_joint_anchor_not_tcp',
        'meaning': 'total_incoming_joint_wrench_not_isolated_external_contact_or_motor_torque',
    }


def _as_array(value, shape=None):
    return robot_geometry.array(value, shape)


def _quat_rotation(quat):
    q = _as_array(quat, (4,))
    length = np.linalg.norm(q)
    if abs(length - 1) > 1e-4:
        raise ValueError('unnormalized quaternion')
    w, x, y, z = q / length
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotation_from_axis(axis, angle):
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _xyz(node, name, default='0 0 0'):
    text = default if node is None else node.get(name, default)
    return _as_array(list(map(float, text.split())), (3,))


def _joint_origin(node):
    translation = _xyz(node, 'xyz')
    roll, pitch, yaw = _xyz(node, 'rpy')
    x, y, z = np.eye(3)
    rotation = _rotation_from_axis(z, yaw) @ _rotation_from_axis(y, pitch)
    return _rigid_transform(rotation @ _rotation_from_axis(x, roll), translation)
