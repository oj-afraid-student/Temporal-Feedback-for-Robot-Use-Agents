from __future__ import annotations

import math


def sample(env, observation, env_idx=0):
    from . import cameras
    from ..telemetry import contact_history, arms

    if env.num_envs != 1 or env_idx != 0:
        raise ValueError('Robot sensing requires one environment per process')
    before = clock(env)
    history = dict(getattr(env, '_temporal_eef_kinematic_history', None) or {})
    camera_rows = cameras.sample(env, observation, before, env_idx)
    robot_state = arms.sample(env, env_idx=env_idx, history=history)
    contact = contact_history.sample(env, env_idx=env_idx)
    after = clock(env)
    if after != before:
        raise RuntimeError(f'Inconsistent robot snapshot across clocks {before} and {after}')
    from ..telemetry.sampling import availability

    status = availability([*camera_rows, robot_state, contact])
    env._temporal_eef_kinematic_history = history
    return {
        'schema': 'temporal_eef-robot-v1',
        'status': status,
        'sample': before,
        'cameras': camera_rows,
        'kinematics': robot_state,
        'contact': contact,
    }


def clock(env):
    from ..telemetry.finger_contact import _step_seconds

    native = getattr(env.sim, 'unwrapped', env.sim)
    step = int(native._sim_step_counter)
    dt = _step_seconds(env)
    if step < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid native physics clock')
    return {'physics_step': step, 'simulation_time_s': step * dt}
