import math


def _summarize_window(samples):
    normal = [s for s in samples if s['normal'] is not None]
    friction = [s for s in samples if s['friction'] is not None]
    duration_s = sum(s['dt'] for s in normal)
    friction_seconds = sum(s['dt'] for s in friction)
    output = {
        'status': 'available'
        if samples and len(normal) == len(friction) == len(samples)
        else 'partial'
        if normal or friction
        else 'unavailable',
        'observed_duration_s': duration_s,
        'missing_sample_count': len(samples) - len(normal),
        'peak_normal_n': max((s['normal_mag'] for s in normal), default=None),
        'mean_normal_n': sum(s['normal_mag'] * s['dt'] for s in normal) / duration_s
        if duration_s
        else None,
        'normal_impulse_w_ns': _time_integral(samples, 'normal'),
        'friction_observed_duration_s': friction_seconds,
        'friction_missing_sample_count': len(samples) - len(friction),
        'peak_friction_n': max((s['friction_mag'] for s in friction), default=None),
        'mean_friction_n': sum(s['friction_mag'] * s['dt'] for s in friction)
        / friction_seconds
        if friction_seconds
        else None,
        'friction_impulse_w_ns': _time_integral(samples, 'friction'),
        'contact_active_duration_s': sum(
            s['dt'] for s in samples if s['active'] is True
        )
        if normal
        else None,
        'latest_contact_interval': None,
    }
    active_steps = [i for i, s in enumerate(samples) if s['active'] is True]
    if active_steps:
        end = active_steps[-1]
        start = end
        while start > 0 and samples[start - 1]['active'] is True:
            start -= 1
        segment = samples[start : end + 1]
        elapsed = sum(s['dt'] for s in segment)
        output['latest_contact_interval'] = {
            'start_s': segment[0]['t'] - segment[0]['dt'],
            'end_s': segment[-1]['t'],
            'duration_s': elapsed,
            'ongoing': end == len(samples) - 1,
            'start_censored': (start == 0) or samples[start - 1]['active'] is None,
            'end_censored': end < len(samples) - 1
            and samples[end + 1]['active'] is None,
            'peak_normal_n': max(s['normal_mag'] for s in segment),
            'mean_normal_n': sum(s['normal_mag'] * s['dt'] for s in segment) / elapsed,
            'normal_impulse_w_ns': _time_integral(segment, 'normal'),
        }
    return output


def _patch_travel(samples):
    last_sample = samples[-1] if samples else None
    output = {
        'status': 'unavailable',
        'reason_code': 'insufficient_contact_history',
        'inference_only': True,
        'centroid_finger_m': last_sample['centroid'] if last_sample else None,
        'delta_finger_m': None,
        'distance_m': None,
        'speed_m_s': None,
    }
    if len(samples) < 2:
        return output
    previous, last_sample = samples[-2:]
    if not all(
        s['active'] is True and s['centroid'] is not None
        for s in (previous, last_sample)
    ):
        output['reason_code'] = 'contact_patch_unavailable'
        return output
    delta = [last_sample['centroid'][i] - previous['centroid'][i] for i in range(3)]
    distance = math.hypot(*delta)
    output.update(
        status='available',
        reason_code=None,
        delta_finger_m=delta,
        distance_m=distance,
        speed_m_s=distance / last_sample['dt'],
    )
    return output


def _force_imbalance(first, second):
    valid = first is not None and second is not None
    return {
        'status': 'available' if valid else 'unavailable',
        'difference_n': first - second if valid else None,
        'normalized_difference': (first - second) / (first + second)
        if valid and first + second
        else 0.0
        if valid
        else None,
    }


def _time_integral(samples, key):
    valid = [s for s in samples if s[key] is not None]
    return (
        [sum(s[key][i] * s['dt'] for s in valid) for i in range(3)] if valid else None
    )
