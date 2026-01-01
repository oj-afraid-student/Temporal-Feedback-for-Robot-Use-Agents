import functools
from contextlib import ExitStack

from . import cameras, sensors
from ..telemetry import contact_history, finger_contact, finger_state
from ..telemetry.formatting import calibration, render_fingers, render_robot


def attach(env):
    if getattr(env, '_temporal_eef_attached', False):
        return env
    if env.num_envs != 1:
        raise ValueError('TemporalEEF uses one two-arm environment per process')
    original_reset = env.reset
    original_capture_reset = env.capture_manager.reset
    original_observe = env.get_obs_batch
    original_close = env.close
    simulator = getattr(env, 'sim', None)
    simulator = getattr(simulator, 'unwrapped', simulator)
    original_index_reset = getattr(simulator, '_reset_idx', None)
    hooks = ExitStack()

    @functools.wraps(original_reset)
    def reset(*args, **kwargs):
        env._temporal_eef_kinematic_history = {}
        finger_contact._STATE['views'].clear()
        return original_reset(*args, **kwargs)

    @functools.wraps(original_capture_reset)
    def reset_capture(*args, **kwargs):
        result = original_capture_reset(*args, **kwargs)
        cameras.prepare(env)
        return result

    @functools.wraps(original_observe)
    def observe(*args, **kwargs):
        cameras.prepare(env)
        before = sensors.clock(env)
        sensor_rows = original_observe(*args, **kwargs)
        for row in sensor_rows:
            if type(row.get('env_idx')) is not int or row['env_idx'] != 0:
                raise ValueError('Unexpected environment in robot observations')
            state = row['state']
            if 'temporal_eef_sensors' in state:
                raise ValueError('Unexpected existing TemporalEEF sensor record')
            fingers = finger_state.sample(env)
            robot = sensors.sample(env, row)
            if sensors.clock(env) != before or robot['sample'] != before:
                raise RuntimeError('RGB and robot sensors crossed a physics step')
            calibrated_sizes = {
                c['name']: c['value']['resolution_wh']
                for c in robot['cameras']
                if c['status'] == 'available'
            }
            text = '\n'.join(
                (
                    f'sample_physics_step={before["physics_step"]}',
                    render_fingers(fingers),
                    render_robot(robot),
                    calibration(robot),
                )
            )
            row['state'] = {
                **state,
                'temporal_eef_sensors': {
                    'physics_step': before['physics_step'],
                    'calibrated_sizes': calibrated_sizes,
                    'text': text,
                },
            }
        return sensor_rows

    @functools.wraps(original_close)
    def close(*args, **kwargs):
        with ExitStack() as cleanup:
            cleanup.callback(original_close, *args, **kwargs)
            hooks.close()

    try:
        hooks.callback(setattr, env, '_temporal_eef_attached', False)
        hooks.callback(setattr, env, 'close', original_close)
        hooks.callback(setattr, env, 'get_obs_batch', original_observe)
        hooks.callback(setattr, env.capture_manager, 'reset', original_capture_reset)
        hooks.callback(setattr, env, 'reset', original_reset)
        if callable(original_index_reset):
            hooks.callback(setattr, simulator, '_reset_idx', original_index_reset)
        hooks.callback(_detach_sensors, env)
        env.reset = reset
        env.capture_manager.reset = reset_capture
        contact_history.attach(env)
        env.get_obs_batch = observe
        env.close = close
        env._temporal_eef_attached = True
    except BaseException:
        hooks.close()
        raise
    return env


def install_after_app():
    import importlib

    module = importlib.import_module('src.eval_client.eval_env')
    original = module.create_eval_env
    if getattr(original, '_temporal_eef_factory', False):
        return ExitStack()
    robot_config = importlib.import_module('env.robot_manager.robot_config.x5')
    original_robot_factory = robot_config.get_robot_config

    @functools.wraps(original)
    def create(*args, **kwargs):
        env = original(*args, **kwargs)
        try:
            return attach(env)
        except BaseException:
            env.close()
            raise

    create._temporal_eef_factory = True
    with ExitStack() as rollback:
        if not finger_contact._STATE['configured']:
            rollback.callback(finger_contact.clear)
            rollback.callback(
                setattr, robot_config, 'get_robot_config', original_robot_factory
            )
        result = finger_contact.install_before_create()
        if result['status'] != 'available':
            raise RuntimeError(
                f'Could not install the X5 contact reporter: {result.get("reason_code")}'
            )
        rollback.callback(setattr, module, 'create_eval_env', original)
        module.create_eval_env = create
        return rollback.pop_all()


def _detach_sensors(env):
    collector = getattr(env, '_temporal_eef_contact_collector', None)
    with ExitStack() as cleanup:
        cleanup.callback(finger_contact._STATE['views'].clear)
        if collector is not None:
            subscription = collector.subscription
            collector.subscription = None
            collector.views.clear()
            collector.env = None
            env._temporal_eef_contact_collector = None
            unsubscribe = getattr(subscription, 'unsubscribe', None)
            if callable(unsubscribe):
                cleanup.callback(unsubscribe)
        cleanup.callback(cameras.detach, env)
