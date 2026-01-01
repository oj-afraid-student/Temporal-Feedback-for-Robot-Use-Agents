from __future__ import annotations

import math
from contextlib import ExitStack

import numpy as np

CAMERA_ORDER = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def sample(env, observation, stamp, env_idx=0):
    if env_idx != 0:
        raise ValueError('Camera calibration requires env_idx=0')
    state = getattr(env, '_temporal_eef_camera', None)
    names = list(env.camera_manager.camera_names[0])
    result = []
    for i, name in enumerate(names):
        row = {
            'name': name,
            'status': 'unavailable',
            'source': 'actual_rgb_render_product',
            'frame': 'env',
            'camera_axes': '+X_right,+Y_down,+Z_forward',
            'matrix_convention': 'column_vectors; destination_from_source',
            'pixel_convention': 'u=column+0.5,v=row+0.5',
            'sample': dict(stamp),
            'value': None,
        }
        try:
            from pxr import Usd, UsdGeom
            from isaacsim.core.utils.stage import get_current_stage
            from env.camera_manager.capture.render_sync import (
                dispatcher_time,
                zero_delay_active,
            )

            if state is None or state['names'] != names:
                raise ValueError('camera_annotator_not_prepared')
            if not zero_delay_active() or dispatcher_time() is None:
                raise ValueError('camera_sync_not_verified')
            if getattr(env, 'use_fabric', True):
                raise ValueError('camera_prim_verification_requires_usd_updates')
            rgb = observation['vision'][name]['color']
            shape = tuple(rgb.shape)
            if len(shape) != 3 or shape[2] not in (3, 4):
                raise ValueError('invalid_original_rgb_shape')
            camera = env.camera_manager.cameras[env_idx][i]
            if camera.get_lens_distortion_model() not in (None, '', 'pinhole'):
                raise ValueError('unsupported_lens_distortion')
            prim = get_current_stage().GetPrimAtPath(camera.prim_path)
            if not prim.IsValid() or not UsdGeom.Camera(prim):
                raise ValueError('invalid_camera_prim')
            camera_to_world = _as_array(
                UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
                    prim
                )
            ).T
            raw = state['annotators'][i].get_data()
            value = decode_render_calibration(
                raw,
                (int(shape[1]), int(shape[0])),
                env.env_origins[env_idx],
                camera_to_world,
            )
            row.update(status='available', value=value)
            row['sample']['render_time_s'] = float(dispatcher_time())
        except Exception as exc:
            row['reason_code'] = 'camera_calibration_unavailable'
            row['error_type'] = type(exc).__name__
        result.append(row)
    return result


def decode_render_calibration(raw, resolution_wh, origin, actual_camera_usd=None):
    width, height = resolution_wh
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError('invalid_resolution')
    if tuple(_as_array(raw['renderProductResolution']).reshape(-1)) != (width, height):
        raise ValueError('render_resolution_mismatch')
    model = _as_array(raw['cameraModel']).reshape(-1)
    if len(model) != 1 or str(model[0]) != 'pinhole':
        raise ValueError('unsupported_lens_model')
    scale = float(raw['metersPerSceneUnit'])
    if not math.isfinite(scale) or not np.isclose(scale, 1.0, atol=1e-9, rtol=0):
        raise ValueError('unsupported_scene_unit')
    projection = _as_array(raw['cameraProjection']).astype(float).reshape(4, 4)
    view = _as_array(raw['cameraViewTransform']).astype(float).reshape(4, 4)
    if not np.isfinite(projection).all() or not np.isfinite(view).all():
        raise ValueError('nonfinite_camera_matrix')
    if not np.allclose(projection[:, 3], [0, 0, -1, 0], atol=1e-6):
        raise ValueError('unsupported_projection')

    def project(points):
        usd = np.c_[points[:, 0], -points[:, 1], -points[:, 2], np.ones(len(points))]
        clip = usd @ projection
        normalized_coords = clip[:, :2] / clip[:, 3:4]
        return np.c_[
            (normalized_coords[:, 0] + 1) * width / 2,
            (1 - normalized_coords[:, 1]) * height / 2,
        ]

    uv = project(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]))
    k = np.array(
        [
            [uv[1, 0] - uv[0, 0], uv[2, 0] - uv[0, 0], uv[0, 0]],
            [uv[1, 1] - uv[0, 1], uv[2, 1] - uv[0, 1], uv[0, 1]],
            [0.0, 0.0, 1.0],
        ]
    )
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError('invalid_intrinsics')
    if abs(k[0, 1]) + abs(k[1, 0]) > 1e-6:
        raise ValueError('unsupported_skew')
    check = np.array([[0.013, -0.021, 0.4], [-0.13, 0.1, 0.7], [0.2, -0.1, 1.3]])
    homogeneous = check @ k.T
    reprojection_error = float(
        np.max(np.abs(project(check) - homogeneous[:, :2] / homogeneous[:, 2:3]))
    )
    if reprojection_error > 1e-5:
        raise ValueError('projection_roundtrip_failed')
    t_cv, pose_error = _camera_extrinsics(view, origin, actual_camera_usd)
    clip_range = _as_array(raw['cameraNearFar']).astype(float).reshape(2)
    if not np.isfinite(clip_range).all() or not 0 < clip_range[0] < clip_range[1]:
        raise ValueError('invalid_camera_clipping')
    fov = [
        math.degrees(
            math.atan(k[0, 2] / k[0, 0]) + math.atan((width - k[0, 2]) / k[0, 0])
        ),
        math.degrees(
            math.atan(k[1, 2] / k[1, 1]) + math.atan((height - k[1, 2]) / k[1, 1])
        ),
    ]
    return {
        'resolution_wh': [width, height],
        'intrinsics_px': k.tolist(),
        'T_env_from_camera_cv': t_cv.tolist(),
        'fov_xy_deg': fov,
        'clipping_range_m': clip_range.tolist(),
        'distortion': {'model': 'pinhole', 'coefficients': []},
        'validation': {
            'projection_error_px': reprojection_error,
            'camera_pose_max_abs_error': pose_error,
        },
    }


def detach(env):
    current = getattr(env, '_temporal_eef_camera', None)
    if current is None:
        return
    env._temporal_eef_camera = None
    with ExitStack() as cleanup:
        for annotator, path in reversed(
            list(zip(current['annotators'], current['paths']))
        ):
            cleanup.callback(annotator.detach, [path])


def prepare(env):
    import omni.replicator.core as rep

    names = list(env.camera_manager.camera_names[0])
    if len(names) != 3 or set(names) != set(CAMERA_ORDER) or env.num_envs != 1:
        raise ValueError(
            'TemporalEEF requires the three original cameras in one environment'
        )
    tiled = list(env.capture_manager.tiled_cameras)
    if len(tiled) < len(names):
        raise RuntimeError('camera_render_products_not_initialized')
    tiled = tiled[: len(names)]
    camera_paths = tuple(str(t._render_product_path) for t in tiled)
    products = tuple(tiled)
    current = getattr(env, '_temporal_eef_camera', None)
    if (
        current is not None
        and current['paths'] == camera_paths
        and len(current['products']) == len(products)
        and all(old is new for old, new in zip(current['products'], products))
    ):
        return
    detach(env)
    annotators = []
    with ExitStack() as rollback:
        for path in camera_paths:
            annotator = rep.AnnotatorRegistry.get_annotator(
                'CameraParams', device='cpu'
            )
            annotator.attach([path])
            rollback.callback(annotator.detach, [path])
            annotators.append(annotator)
        env._temporal_eef_camera = {
            'paths': camera_paths,
            'products': products,
            'annotators': annotators,
            'names': names,
        }
        rollback.pop_all()


def _as_array(value):
    for name in ('detach', 'cpu', 'numpy'):
        method = getattr(value, name, None)
        if callable(method):
            value = method()
    return np.asarray(value)


def _camera_extrinsics(view, origin, actual_camera_usd):
    t_usd = np.linalg.inv(view.T)
    if not np.allclose(t_usd[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('invalid_camera_transform')
    r = t_usd[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(r), 1.0, atol=1e-5
    ):
        raise ValueError('nonrigid_camera_transform')
    pose_error = None
    if actual_camera_usd is not None:
        pose_error = float(np.max(np.abs(t_usd - _as_array(actual_camera_usd))))
        if not math.isfinite(pose_error) or pose_error > 1e-4:
            raise ValueError('camera_rgb_state_mismatch')
    origin = _as_array(origin).astype(float).reshape(3)
    if not np.isfinite(origin).all():
        raise ValueError('invalid_robot_environment_origin')
    camera_transform = t_usd @ np.diag([1.0, -1.0, -1.0, 1.0])
    camera_transform[:3, 3] -= origin
    return camera_transform, pose_error
