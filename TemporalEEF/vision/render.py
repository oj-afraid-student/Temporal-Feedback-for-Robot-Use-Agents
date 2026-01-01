import base64
import io
import numpy as np
from PIL import Image


def predicted_image(backend, rgb):
    pixels = np.array(rgb[:, :, :3], copy=True, order='C')
    pixels.setflags(write=False)
    try:
        depth = backend.infer(pixels)
    except Exception as exc:
        return None, f'prediction failed ({type(exc).__name__})'
    if (
        not isinstance(depth, np.ndarray)
        or depth.dtype != np.float32
        or depth.shape != pixels.shape[:2]
    ):
        return None, 'prediction shape or dtype mismatch'
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return None, 'no positive finite predictions'
    buffer = io.BytesIO()
    Image.fromarray(colorize(depth, valid)).save(buffer, format='PNG')
    uri = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    return uri, None


def colorize(depth, valid):
    anchors = np.array(
        [[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]], float
    )
    loc = np.clip(np.where(valid, depth, 0) * 2.0, 0.0, 4.0)
    low = np.minimum(loc.astype(int), 3)
    fraction = (loc - low)[..., None]
    frame = np.rint(anchors[low] * (1 - fraction) + anchors[low + 1] * fraction).astype(
        np.uint8
    )
    frame[valid & (depth > 2.0)] = (255, 255, 255)
    frame[~valid] = (255, 0, 255)
    return frame
