from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from time import monotonic
import re
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from src.backend.inference.predict import ModelNotConfiguredError, configured_checkpoint, predict_image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8_000
MAX_IMAGE_PIXELS = 24_000_000
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASK_LIMIT = 16
MASK_TTL = 600
_masks = OrderedDict()
_lock = Lock()


def prune():
    now = monotonic()
    while _masks and (len(_masks) > MASK_LIMIT or next(iter(_masks.values()))[0] <= now):
        _masks.popitem(last=False)


MASK_NAME = re.compile(r"^[0-9a-f]{32}_mask\.png$")

app = FastAPI(title="AquaVision AI API", version="0.1.0")

@app.get("/", include_in_schema=False)
def preview() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "preview.html", media_type="text/html")

@app.get("/health")
def health() -> dict[str, str]:
    model_path = configured_checkpoint()
    return {
        "status": "ok",
        "model": "ready" if model_path.is_file() else "not configured",
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict[str, object]:
    with file.file as upload:
        content = upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Choose an image to analyze.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(content)) as image:
            if getattr(image, "is_animated", False):
                raise HTTPException(status_code=415, detail="Choose a single still image, not an animation.")
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(status_code=415, detail="Use a JPEG, PNG, or WebP image.")
            if max(image.size) > MAX_IMAGE_DIMENSION or image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions are too large.")
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error

    try:
        with Image.open(BytesIO(content)) as image:
            image = ImageOps.exif_transpose(image)
            expected_shape = (image.height, image.width)
            result = predict_image(image)
    except ModelNotConfiguredError as error:
        raise HTTPException(status_code=503, detail="Model unavailable. Run python fetch_model.py.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="The image could not be decoded.") from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="The image could not be analyzed.") from error

    mask = np.asarray(result.get("mask"))
    score = result.get("score")
    if mask.ndim != 2 or mask.size == 0 or mask.dtype.kind not in "iuf" or not np.isfinite(mask).all():
        raise HTTPException(status_code=500, detail="The model returned an invalid segmentation mask.")
    if not isinstance(score, (int, float)) or not np.isfinite(score) or not 0 <= score <= 1:
        raise HTTPException(status_code=500, detail="The model returned an invalid score.")

    if mask.shape != expected_shape or not np.isin(mask, [0, 255]).all():
        raise HTTPException(status_code=500, detail="Expected a binary mask matching the image.")
    mask_image = mask.astype(np.uint8)
    mask_filename = f"{uuid.uuid4().hex}_mask.png"
    output = BytesIO()
    Image.fromarray(mask_image).save(output, format="PNG")
    with _lock:
        _masks[mask_filename] = (monotonic() + MASK_TTL, output.getvalue())
        prune()

    return {
        "status": "success",
        "score": float(score),
        "water_fraction": float(np.count_nonzero(mask_image) / mask_image.size),
        "model": result["model"],
        "mask_url": f"/mask/{mask_filename}",
    }


@app.get("/mask/{mask_file}")
def get_mask(mask_file: str) -> Response:
    if not MASK_NAME.fullmatch(mask_file):
        raise HTTPException(status_code=404, detail="Mask not found.")
    with _lock:
        prune()
        item = _masks.get(mask_file)
    if item is None:
        raise HTTPException(status_code=404, detail="Mask expired or unavailable.")
    return Response(item[1], media_type="image/png", headers={"Cache-Control": "no-store"})
