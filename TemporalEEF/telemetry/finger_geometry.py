from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET


_REASONS = frozenset(
    {
        'invalid_joint_names',
        'urdf_unreadable',
        'urdf_invalid',
        'joint_not_found',
        'unsupported_joint_type',
        'invalid_joint_geometry',
        'invalid_joint_limits',
        'calibration_unavailable',
        'invalid_positions',
        'incomplete_positions',
    }
)


def calibration_from_urdf(path, joint_names):
    report = {
        'status': 'unavailable',
        'reason_code': None,
        'joint_names': [],
        'joints': [],
        'pair_geometry': None,
        'usd_consistency': 'unverified',
        'inner_working_surfaces': 'uncalibrated',
    }
    if isinstance(joint_names, (str, bytes)):
        report['reason_code'] = 'invalid_joint_names'
        return report
    try:
        joint_order = list(joint_names)
        if (
            not joint_order
            or any(not isinstance(n, str) or not n for n in joint_order)
            or len(set(joint_order)) != len(joint_order)
        ):
            raise ValueError()
    except (TypeError, ValueError):
        report['reason_code'] = 'invalid_joint_names'
        return report
    report['joint_names'] = joint_order
    try:
        raw = Path(path).read_bytes()
    except (OSError, TypeError, ValueError):
        report['reason_code'] = 'urdf_unreadable'
        return report
    try:
        root = ET.fromstring(raw)
        if root.tag != 'robot':
            raise ValueError()
    except (ET.ParseError, ValueError):
        report['reason_code'] = 'urdf_invalid'
        return report
    joints = []
    for name in joint_order:
        matches = [n for n in root.findall('joint') if n.get('name') == name]
        if len(matches) != 1:
            report['reason_code'] = 'joint_not_found'
            return report
        node = matches[0]
        if node.get('type') != 'prismatic':
            report['reason_code'] = 'unsupported_joint_type'
            return report
        try:
            parent, child = (
                node.find('parent').get('link'),
                node.find('child').get('link'),
            )
            if not parent or not child:
                raise ValueError()
            origin, axis_node = node.find('origin'), node.find('axis')
            xyz = _numeric_vector(origin.get('xyz') if origin is not None else None, '0 0 0')
            rpy = _numeric_vector(origin.get('rpy') if origin is not None else None, '0 0 0')
            axis = _numeric_vector(
                axis_node.get('xyz') if axis_node is not None else None, '1 0 0'
            )
            norm = math.sqrt(_inner_product(axis, axis))
            if not math.isfinite(norm) or norm < 1e-12:
                raise ValueError()
            axis_parent = _apply_rpy([x / norm for x in axis], rpy)
        except (AttributeError, TypeError, ValueError, OverflowError):
            report['reason_code'] = 'invalid_joint_geometry'
            return report
        try:
            travel_limits = node.find('limit')
            lower, upper = (
                float(travel_limits.get('lower')),
                float(travel_limits.get('upper')),
            )
            if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
                raise ValueError()
        except (AttributeError, TypeError, ValueError):
            report['reason_code'] = 'invalid_joint_limits'
            return report
        joints.append(
            {
                'name': name,
                'type': 'prismatic',
                'parent': parent,
                'child': child,
                'origin_xyz_m': xyz,
                'origin_rpy_rad': rpy,
                'axis_parent': axis_parent,
                'lower_m': lower,
                'upper_m': upper,
                'mimic': dict(node.find('mimic').attrib)
                if node.find('mimic') is not None
                else None,
            }
        )
    report.update(
        status='available',
        joints=joints,
        pair_geometry=_paired_axes(joints),
        urdf_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return report


def aperture_from_positions(qs, calibration):
    report = {
        'status': 'unavailable',
        'reason_code': None,
        'joint_names': [],
        'joint_positions_m': [],
        'joint_limits_m': [],
        'joint_position_from_lower_m': [],
        'joint_limit_fractions': [],
        'joint_position_within_limits': [],
        'opening_travel_from_joint_zero_m': None,
        'opening_travel_status': 'unavailable',
        'gap_m': None,
        'gap_status': 'unknown',
        'gap_reason_code': 'inner_working_surfaces_not_calibrated',
        'usd_consistency': 'unverified',
    }
    if not isinstance(calibration, Mapping) or calibration.get('status') != 'available':
        reason = (
            calibration.get('reason_code') if isinstance(calibration, Mapping) else None
        )
        report['reason_code'] = (
            reason
            if isinstance(reason, str) and reason in _REASONS
            else 'calibration_unavailable'
        )
        return report
    try:
        joints = calibration['joints']
        joint_order = [j['name'] for j in joints]
        travel_limits = [[_finite_scalar(j['lower_m']), _finite_scalar(j['upper_m'])] for j in joints]
        if not joints or any(upper <= lower for lower, upper in travel_limits):
            raise ValueError()
    except (KeyError, TypeError, ValueError, OverflowError):
        report['reason_code'] = 'calibration_unavailable'
        return report
    report.update(joint_names=joint_order, joint_limits_m=travel_limits)
    try:
        if isinstance(qs, Mapping):
            positions = [qs.get(name) for name in joint_order]
        elif isinstance(qs, (str, bytes)):
            raise ValueError()
        else:
            positions = list(qs)
            if len(positions) != len(joint_order):
                raise ValueError()
    except (TypeError, ValueError):
        positions = [None] * len(joint_order)
        report['reason_code'] = 'invalid_positions'
    for value, (lower, upper) in zip(positions, travel_limits):
        try:
            q = _finite_scalar(value)
        except (TypeError, ValueError, OverflowError):
            q = None
        report['joint_positions_m'].append(q)
        report['joint_position_from_lower_m'].append(
            q - lower if q is not None else None
        )
        report['joint_limit_fractions'].append(
            (q - lower) / (upper - lower) if q is not None else None
        )
        report['joint_position_within_limits'].append(
            lower <= q <= upper if q is not None else None
        )
    valid_count = sum(q is not None for q in report['joint_positions_m'])
    report['status'] = (
        'available'
        if valid_count == len(joint_order)
        else 'partial'
        if valid_count
        else 'unavailable'
    )
    if valid_count != len(joint_order):
        report['reason_code'] = report['reason_code'] or 'incomplete_positions'
        return report
    pair_geometry = calibration.get('pair_geometry')
    if pair_geometry is not None:
        try:
            coefficients = [_finite_scalar(x) for x in pair_geometry['travel_coefficients']]
            if len(coefficients) != len(joint_order):
                raise ValueError()
            travel = _inner_product(coefficients, report['joint_positions_m'])
            if not math.isfinite(travel):
                raise ValueError()
            report.update(
                opening_travel_from_joint_zero_m=travel,
                opening_travel_status='urdf_kinematic_estimate',
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    return report


def _finite_scalar(value):
    if value is None or isinstance(value, (bool, str, bytes)):
        raise ValueError('not a finite number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('not a finite number')
    return value


def _numeric_vector(text, default):
    report = [float(x) for x in (text if text is not None else default).split()]
    if len(report) != 3 or not all(math.isfinite(x) for x in report):
        raise ValueError('invalid vector')
    return report


def _inner_product(a, b):
    return sum(x * y for x, y in zip(a, b))


def _apply_rpy(v, rpy):
    r, p, y = rpy
    cos_roll, sin_roll, cos_pitch, sin_pitch, cos_yaw, sin_yaw = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    x, yy, z = v
    yy, z = cos_roll * yy - sin_roll * z, sin_roll * yy + cos_roll * z
    x, z = cos_pitch * x + sin_pitch * z, -sin_pitch * x + cos_pitch * z
    return [cos_yaw * x - sin_yaw * yy, sin_yaw * x + cos_yaw * yy, z]


def _paired_axes(joints):
    if len(joints) != 2 or joints[0]['parent'] != joints[1]['parent']:
        return None
    first, second = joints
    a, b = first['axis_parent'], second['axis_parent']
    if abs(_inner_product(a, b) + 1.0) > 1e-8:
        return None
    delta = [x - y for x, y in zip(first['origin_xyz_m'], second['origin_xyz_m'])]
    projection = _inner_product(delta, a)
    if abs(projection) < 1e-10:
        return None
    axis = [x * (1.0 if projection > 0 else -1.0) for x in a]
    return {
        'parent': first['parent'],
        'opening_axis_parent': axis,
        'travel_coefficients': [_inner_product(a, axis), -_inner_product(b, axis)],
        'reference_origin_separation_m': _inner_product(delta, axis),
        'meaning': 'projected child-frame origin separation; not inner working-surface gap',
    }
