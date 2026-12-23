from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_NAME = "SegFormer-B0 (ADE20K, ONNX int8)"
# The checkpoint's ADE20K label IDs for water, sea, river, pool, waterfall, and lake.
WATER_CLASSES = (21, 26, 60, 109, 113, 128)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[3] / "models" / "segformer-ade20k.onnx"


@lru_cache(maxsize=1)
def load_session(checkpoint: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(checkpoint), sess_options=options, providers=["CPUExecutionProvider"])


def segment(image: Image.Image, checkpoint: Path) -> dict[str, object]:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize((512, 512), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.ascontiguousarray(((pixels - MEAN) / STD).transpose(2, 0, 1)[None])

    session = load_session(checkpoint)
    logits, = session.run(None, {session.get_inputs()[0].name: tensor})
    if logits.ndim != 4 or logits.shape[:2] != (1, 150) or not np.isfinite(logits).all():
        raise ValueError("Expected finite ADE20K segmentation logits.")

    labels = np.argmax(logits[0], axis=0)
    small_mask = np.isin(labels, WATER_CLASSES).astype(np.uint8) * 255
    mask_image = Image.fromarray(small_mask).resize(rgb.size, Image.Resampling.NEAREST)
    mask = np.asarray(mask_image)
    coverage = float(np.count_nonzero(mask) / mask.size)
    return {"mask": mask, "score": coverage, "water_fraction": coverage, "model": MODEL_NAME}
