from __future__ import annotations

import asyncio
import io
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

try:
    import onnxruntime as ort
except Exception as exc:  # pragma: no cover - reported through /health
    ort = None
    ORT_IMPORT_ERROR = str(exc)
else:
    ORT_IMPORT_ERROR = ""


APP_DIR = Path(__file__).resolve().parent
MODEL_URL = (
    "https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/resolve/"
    "876201bcdaa7edbc4b087c666e11e15482801021/Real-ESRGAN-x4plus.onnx"
)
MODEL_PATH = Path(os.getenv("UPSCALE_MODEL_PATH", APP_DIR / "models" / "Real-ESRGAN-x4plus.onnx"))
ALLOW_CPU_UPSCALE = os.getenv("ALLOW_CPU_UPSCALE", "").lower() in {"1", "true", "yes"}
DEFAULT_TILE_SIZE = int(os.getenv("UPSCALE_TILE_SIZE", "256"))
OVERLAP = int(os.getenv("UPSCALE_TILE_OVERLAP", "16"))
SCALE = 4

app = FastAPI(title="Pixel Drip Local AI Upscale", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_session = None
_session_info: dict[str, Any] = {}
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def _available_providers() -> list[str]:
    if ort is None:
        return []
    return list(ort.get_available_providers())


def _preferred_providers() -> list[str]:
    available = _available_providers()
    providers: list[str] = []
    for name in ("CUDAExecutionProvider", "DmlExecutionProvider"):
        if name in available:
            providers.append(name)
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    return providers


def _is_gpu_provider(provider: str) -> bool:
    return provider in {"CUDAExecutionProvider", "DmlExecutionProvider"}


def _download_model() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024 * 1024:
        return

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(MODEL_PATH)


def _get_static_input_size(session: Any) -> int | None:
    input_name = session.get_inputs()[0].name
    shape = session.get_inputs()[0].shape
    if len(shape) >= 4 and isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] == shape[3]:
        return int(shape[2])
    return None


def _load_session() -> Any:
    global _session, _session_info
    if _session is not None:
        return _session

    with _load_lock:
        if _session is not None:
            return _session
        if ort is None:
            raise RuntimeError(f"onnxruntime import failed: {ORT_IMPORT_ERROR}")

        started = time.perf_counter()
        _download_model()
        providers = _preferred_providers()
        if not providers:
            raise RuntimeError("No ONNX Runtime execution providers available.")

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(MODEL_PATH), sess_options=session_options, providers=providers)
        active_provider = session.get_providers()[0]
        _session = session
        _session_info = {
            "model_path": str(MODEL_PATH),
            "providers_requested": providers,
            "providers_active": session.get_providers(),
            "active_provider": active_provider,
            "gpu_available": _is_gpu_provider(active_provider),
            "static_input_size": _get_static_input_size(session),
            "load_ms": round((time.perf_counter() - started) * 1000),
        }
        return _session


def _health_payload(load: bool = False) -> dict[str, Any]:
    error = ""
    if load:
        try:
            _load_session()
        except Exception as exc:
            error = str(exc)

    return {
        "ok": not error and ort is not None,
        "loaded": _session is not None,
        "gpu_available": bool(_session_info.get("gpu_available")),
        "allow_cpu_upscale": ALLOW_CPU_UPSCALE,
        "active_provider": _session_info.get("active_provider"),
        "available_providers": _available_providers(),
        "model_path": str(MODEL_PATH),
        "model_cached": MODEL_PATH.exists(),
        "model_url": MODEL_URL,
        "tile_size": DEFAULT_TILE_SIZE,
        "tile_overlap": OVERLAP,
        "error": error or ORT_IMPORT_ERROR,
        **_session_info,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return _health_payload(load=False)


@app.post("/preload")
def preload() -> dict[str, Any]:
    return _health_payload(load=True)


def _prepare_input_image(raw: bytes, target_width: int, target_height: int) -> Image.Image:
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_width and target_height must be positive.")

    image = Image.open(io.BytesIO(raw))
    image = ImageOps.exif_transpose(image).convert("RGB")

    min_input_w = max(1, int(np.ceil(target_width / SCALE)))
    min_input_h = max(1, int(np.ceil(target_height / SCALE)))
    if image.width < min_input_w or image.height < min_input_h:
        image = image.resize((min_input_w, min_input_h), Image.Resampling.LANCZOS)
    return image


def _image_to_tensor(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, :, :, :]


def _tensor_to_image(tensor: Any) -> Image.Image:
    data = tensor
    if hasattr(data, "numpy"):
        data = data.numpy()
    data = np.asarray(data)
    if data.ndim == 4:
        data = data[0]
    if data.ndim != 3:
        raise ValueError(f"Unexpected model output shape: {data.shape}")
    if data.shape[0] in (1, 3):
        data = np.transpose(data, (1, 2, 0))
    if data.shape[2] == 1:
        data = np.repeat(data, 3, axis=2)

    mult = 1.0 if float(np.nanmax(data[: min(16, data.shape[0]), : min(16, data.shape[1])])) > 2 else 255.0
    data = np.clip(data * mult, 0, 255).astype(np.uint8)
    return Image.fromarray(data[:, :, :3], "RGB")


def _pad_to_size(image: Image.Image, width: int, height: int, left: int, top: int) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8)
    right = width - image.width - left
    bottom = height - image.height - top
    arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="edge")
    return Image.fromarray(arr, "RGB")


def _run_model_tile(session: Any, image: Image.Image) -> Image.Image:
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    feeds = {input_name: _image_to_tensor(image)}
    outputs = session.run([output_name], feeds)
    return _tensor_to_image(outputs[0])


def _tile_weight_mask(
    width: int,
    height: int,
    feather_x: int,
    feather_y: int,
    touches_left: bool,
    touches_top: bool,
    touches_right: bool,
    touches_bottom: bool,
) -> np.ndarray:
    mask_x = np.ones(width, dtype=np.float32)
    mask_y = np.ones(height, dtype=np.float32)

    if feather_x > 0 and not touches_left:
        ramp = np.linspace(0.0, 1.0, min(feather_x, width), endpoint=True, dtype=np.float32)
        mask_x[: ramp.size] = np.minimum(mask_x[: ramp.size], ramp)
    if feather_x > 0 and not touches_right:
        ramp = np.linspace(1.0, 0.0, min(feather_x, width), endpoint=True, dtype=np.float32)
        mask_x[-ramp.size :] = np.minimum(mask_x[-ramp.size :], ramp)
    if feather_y > 0 and not touches_top:
        ramp = np.linspace(0.0, 1.0, min(feather_y, height), endpoint=True, dtype=np.float32)
        mask_y[: ramp.size] = np.minimum(mask_y[: ramp.size], ramp)
    if feather_y > 0 and not touches_bottom:
        ramp = np.linspace(1.0, 0.0, min(feather_y, height), endpoint=True, dtype=np.float32)
        mask_y[-ramp.size :] = np.minimum(mask_y[-ramp.size :], ramp)

    return mask_y[:, None] * mask_x[None, :]


def _paste_weighted(
    accum: np.ndarray,
    weights: np.ndarray,
    tile: Image.Image,
    box: tuple[int, int, int, int],
    source_box: tuple[int, int, int, int],
    input_size: tuple[int, int],
) -> None:
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return

    tile = tile.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
    tile_arr = np.asarray(tile, dtype=np.float32)

    input_w, input_h = input_size
    sx0, sy0, sx1, sy1 = source_box
    feather_x = max(1, int(round(OVERLAP * SCALE * (right - left) / max(1, (sx1 - sx0) * SCALE))))
    feather_y = max(1, int(round(OVERLAP * SCALE * (bottom - top) / max(1, (sy1 - sy0) * SCALE))))
    mask = _tile_weight_mask(
        right - left,
        bottom - top,
        feather_x,
        feather_y,
        sx0 <= 0,
        sy0 <= 0,
        sx1 >= input_w,
        sy1 >= input_h,
    )

    accum[top:bottom, left:right, :] += tile_arr * mask[:, :, None]
    weights[top:bottom, left:right] += mask


def _upscale_to_target(raw: bytes, target_width: int, target_height: int) -> tuple[bytes, dict[str, str]]:
    session = _load_session()
    active_provider = session.get_providers()[0]
    if not _is_gpu_provider(active_provider) and not ALLOW_CPU_UPSCALE:
        raise RuntimeError(
            "GPU backend is not available. Install onnxruntime-gpu or onnxruntime-directml, "
            "or set ALLOW_CPU_UPSCALE=1 for slow CPU debug."
        )

    image = _prepare_input_image(raw, target_width, target_height)
    input_w, input_h = image.size
    static_size = _get_static_input_size(session)
    tile_size = static_size or DEFAULT_TILE_SIZE
    tile_size = max(64, tile_size)
    if static_size:
        step = max(32, tile_size - OVERLAP * 2)
    else:
        step = max(64, DEFAULT_TILE_SIZE)

    accum = np.zeros((target_height, target_width, 3), dtype=np.float32)
    weights = np.zeros((target_height, target_width), dtype=np.float32)
    virtual_w = input_w * SCALE
    virtual_h = input_h * SCALE

    with _run_lock:
        for y0 in range(0, input_h, step):
            for x0 in range(0, input_w, step):
                x1 = min(input_w, x0 + step)
                y1 = min(input_h, y0 + step)
                want_x0 = x0 - OVERLAP
                want_y0 = y0 - OVERLAP
                want_x1 = x1 + OVERLAP
                want_y1 = y1 + OVERLAP
                crop_x0 = max(0, want_x0)
                crop_y0 = max(0, want_y0)
                crop_x1 = min(input_w, want_x1)
                crop_y1 = min(input_h, want_y1)
                crop = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))

                pad_left = crop_x0 - want_x0
                pad_top = crop_y0 - want_y0
                feed = crop
                if static_size:
                    feed = _pad_to_size(crop, static_size, static_size, pad_left, pad_top)

                out_tile = _run_model_tile(session, feed)
                if static_size:
                    scale_x = out_tile.width / static_size
                    scale_y = out_tile.height / static_size
                    out_tile = out_tile.crop(
                        (
                            round(pad_left * scale_x),
                            round(pad_top * scale_y),
                            round((pad_left + crop.width) * scale_x),
                            round((pad_top + crop.height) * scale_y),
                        )
                    )

                src_virtual = (crop_x0 * SCALE, crop_y0 * SCALE, crop_x1 * SCALE, crop_y1 * SCALE)
                target_box = (
                    round(src_virtual[0] * target_width / virtual_w),
                    round(src_virtual[1] * target_height / virtual_h),
                    round(src_virtual[2] * target_width / virtual_w),
                    round(src_virtual[3] * target_height / virtual_h),
                )
                _paste_weighted(accum, weights, out_tile, target_box, (crop_x0, crop_y0, crop_x1, crop_y1), image.size)

    weights = np.maximum(weights, 1e-6)
    result = np.clip(accum / weights[:, :, None], 0, 255).astype(np.uint8)
    output = Image.fromarray(result, "RGB")
    buf = io.BytesIO()
    output.save(buf, format="PNG", optimize=True)
    headers = {
        "X-Upscale-Provider": active_provider,
        "X-Upscale-Input-Size": f"{input_w}x{input_h}",
        "X-Upscale-Tile-Size": str(tile_size),
    }
    return buf.getvalue(), headers


@app.post("/upscale")
async def upscale(
    image: UploadFile = File(...),
    target_width: int = Form(...),
    target_height: int = Form(...),
) -> Response:
    raw = await image.read()
    started = time.perf_counter()
    try:
        data, headers = await run_in_threadpool(_upscale_to_target, raw, target_width, target_height)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    headers["X-Upscale-Elapsed-Ms"] = str(round((time.perf_counter() - started) * 1000))
    return Response(content=data, media_type="image/png", headers=headers)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
