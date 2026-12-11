"""Image -> embedding with a frozen MobileNetV3-Large (MediaPipe image embedder).

The same code path is used by the offline evaluation and by the web app, so the
numbers in ``eval/`` describe exactly what the app runs.

Seven fixed views of every photo are embedded and concatenated (7 x 1280 = 8960
numbers): the full frame, the centre square, the four quadrants and the inner
half. Mass depends on how much of the frame the food fills *and* on what it
is; the close-up views carry the second part. On the Nutrition5k training
split this cut cross-validated error from 21% (full frame only) to 17% of mean mass.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobilenet_v3_large_embedder.onnx"
SIDE = 224
DIM_PER_VIEW = 1280
N_VIEWS = 7
DIM = DIM_PER_VIEW * N_VIEWS


def load_image(data: bytes | str | Path | Image.Image) -> Image.Image:
    """Open a photo, apply the EXIF rotation phones store, return RGB."""
    if isinstance(data, Image.Image):
        img = data
    elif isinstance(data, (bytes, bytearray)):
        img = Image.open(io.BytesIO(data))
    else:
        img = Image.open(data)
    return ImageOps.exif_transpose(img).convert("RGB")


def views(img: Image.Image) -> list[Image.Image]:
    w, h = img.size
    s = min(w, h)
    boxes = [
        (0, 0, w, h),                                              # full frame
        ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2),  # centre square
        (0, 0, w // 2, h // 2),                                    # quadrants
        (0, h // 2, w // 2, h),
        (w // 2, 0, w, h // 2),
        (w // 2, h // 2, w, h),
        (w // 4, h // 4, 3 * w // 4, 3 * h // 4),                  # inner half
    ]
    return [img.crop(b).resize((SIDE, SIDE), Image.BILINEAR) for b in boxes]


class Embedder:
    def __init__(self, model_path: str | Path = MODEL_PATH, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name

    def embed(self, img: Image.Image) -> np.ndarray:
        out = []
        for v in views(img):
            x = np.asarray(v, dtype=np.float32)[None] / 255.0
            out.append(self._sess.run(None, {self._input: x})[0][0])
        return np.concatenate(out).astype(np.float32)


_default: Embedder | None = None


def default_embedder() -> Embedder:
    global _default
    if _default is None:
        _default = Embedder()
    return _default
