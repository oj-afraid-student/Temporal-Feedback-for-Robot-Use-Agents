from dataclasses import dataclass
import hashlib
import os

import numpy as np

from .estimator import CAMERA_ORDER, GUIDE as DEPTH_GUIDE, MetricDepthEstimator
from .render import predicted_image
from ..telemetry.formatting import GRIPPER_GUIDE, GEOMETRY_GUIDE


SENSOR_GUIDE = '\n\n'.join((GRIPPER_GUIDE, GEOMETRY_GUIDE, DEPTH_GUIDE))


def _frame_signature(camera, image, sizes):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] not in (3, 4)
        or min(image.shape[:2]) < 1
    ):
        raise ValueError(f'Invalid original RGB observation for {camera}')
    size = sizes.get(camera)
    if size is not None and list(image.shape[:2][::-1]) != size:
        raise ValueError(f'{camera} calibration resolution differs from the RGB frame')
    pixels = np.ascontiguousarray(image[..., :3])
    return image.shape[:2], hashlib.sha256(pixels).digest()


@dataclass(frozen=True)
class DepthView:
    signature: tuple
    uri: str



class SensorFusion:

    guide = SENSOR_GUIDE

    def __init__(self, task_env, *, checkpoint_dir=None, device=None, backend=None):
        self.backend = (
            backend
            if backend is not None
            else MetricDepthEstimator(
                checkpoint_dir or os.environ.get('TEMPORAL_EEF_DEPTHPRO_CHECKPOINT'),
                device or os.environ.get('TEMPORAL_EEF_DEPTHPRO_DEVICE', 'cuda:0'),
            )
        )
        self._step = -1
        self._views = {}

    def enrich(self, observation):
        if self._views is None:
            raise RuntimeError('Cannot sample depth after episode cleanup')
        record = observation.state.get('temporal_eef_sensors')
        if not isinstance(record, dict):
            raise RuntimeError('No sensor snapshot. Check simulation.launch and reset the environment.')
        step = record['physics_step']
        if type(step) is not int or step < 0 or step < self._step:
            raise ValueError(f'Invalid sensor step {step!r} after {self._step}')
        if set(observation.images) != set(CAMERA_ORDER):
            raise ValueError(f'Unexpected views at step {step}: {tuple(observation.images)}')

        views, parts = {}, []
        for camera in CAMERA_ORDER:
            image = observation.images[camera]
            key = _frame_signature(camera, image, record['calibrated_sizes'])
            view = self._views.get(camera)
            label = f'{camera} depth at physics step {step}'
            if view is None or view.signature != key:
                uri, reason = predicted_image(self.backend, image)
                if reason:
                    parts.append({'type': 'text', 'text': f'{label} unavailable ({reason})'})
                    continue
                view = DepthView(key, uri)
            views[camera] = view
            parts.append({'type': 'text', 'text': label})
            parts.append({'type': 'image_url', 'image_url': {'url': view.uri}})
        self._views, self._step = views, step
        return record['text'], parts

    def close(self):
        if self._views is not None and hasattr(self.backend, 'close'):
            self.backend.close()
        self._views = None
