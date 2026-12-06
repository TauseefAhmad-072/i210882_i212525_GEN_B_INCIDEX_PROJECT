"""Multimodal YOLOv11 scene hazard & traffic damage detector (Extended Feature X2).
Loads weights from ml/models/industrial/*.pt and ml/models/traffic/*.pt with graceful fallback."""
import io
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from app.config import settings
from app.services import provenance

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {}
_TRAFFIC_HINTS = re.compile(
    r"\b(vehicle|car|truck|bus|motorcycle|forklift|highway|road|roadway|traffic|collision|crash|bumper|lane)\b",
    re.IGNORECASE,
)


def find_weights(domain: Literal["industrial", "traffic"]) -> Path | None:
    folder = settings.models_dir / domain
    if not folder.exists():
        return None
    pts = sorted(folder.glob("*.pt"))
    if not pts:
        return None
    for p in pts:
        if "best" in p.stem.lower():
            return p
    return pts[0]


def _load_model(weight_path: Path):
    key = str(weight_path.resolve())
    with _MODEL_LOCK:
        if key in _MODELS:
            return _MODELS[key]
        from ultralytics import YOLO

        model = YOLO(str(weight_path))
        _MODELS[key] = model
        return model


def _decode_image(image_bytes: bytes):
    """Validate and decode image bytes to BGR numpy array."""
    import numpy as np
    from PIL import Image

    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Invalid image file: {e}") from e
    rgb = np.array(pil_img)
    return rgb[:, :, ::-1].copy()  # RGB -> BGR


def _save_annotated(bgr_img, out_path: Path) -> None:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = bgr_img[:, :, ::-1]
    Image.fromarray(rgb).save(out_path, format="JPEG", quality=90)


def _run_domain(
    bgr_img,
    domain: Literal["industrial", "traffic"],
    case_id: str | None,
) -> dict[str, Any]:
    weight = find_weights(domain)
    if weight is None:
        provenance.log_ai_call(
            component="yolo",
            model_name=f"{domain}:missing",
            latency_ms=0,
            status="fallback",
            error=f"No .pt weights found in {settings.models_dir / domain}",
            case_id=case_id,
            prompt_version="yolo11-v1",
            cost_usd=0.0,
        )
        return {"available": False, "domain": domain, "model_name": None, "detections": [], "plotted": None, "error": "weights missing"}

    t0 = time.perf_counter()
    try:
        model = _load_model(weight)
        preds = model.predict(source=bgr_img, conf=settings.yolo_confidence_threshold, verbose=False)
        res = preds[0]
        names = getattr(res, "names", None) or getattr(model, "names", {})
        detections: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            clss = res.boxes.cls.cpu().tolist()
            for box, cf, cid in zip(xyxy, confs, clss):
                cls_name = names.get(int(cid), f"class_{int(cid)}") if isinstance(names, dict) else str(names[int(cid)])
                detections.append({
                    "class_name": cls_name,
                    "confidence": round(float(cf), 4),
                    "domain": domain,
                    "bbox": [round(float(v), 1) for v in box],
                })
        detections.sort(key=lambda d: -d["confidence"])
        plotted = res.plot()
        provenance.log_ai_call(
            component="yolo",
            model_name=weight.name,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            status="ok",
            error=None,
            case_id=case_id,
            prompt_version="yolo11-v1",
            cost_usd=0.0,
        )
        return {
            "available": True,
            "domain": domain,
            "model_name": weight.name,
            "detections": detections,
            "plotted": plotted,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        provenance.log_ai_call(
            component="yolo",
            model_name=weight.name,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            status="error",
            error=str(e),
            case_id=case_id,
            prompt_version="yolo11-v1",
            cost_usd=0.0,
        )
        return {"available": False, "domain": domain, "model_name": weight.name, "detections": [], "plotted": None, "error": str(e)}


def _domain_score(run_res: dict[str, Any], text: str | None) -> tuple[float, float]:
    dets = run_res.get("detections") or []
    # De-prioritize negative class "No Accident (0%)" when choosing domain in auto mode
    positive = [d["confidence"] for d in dets if not d["class_name"].lower().startswith("no accident")]
    max_pos = max(positive, default=0.0)
    max_any = max((d["confidence"] for d in dets), default=0.0)
    prior = 0.05 if (run_res["domain"] == "traffic" and text and _TRAFFIC_HINTS.search(text)) else 0.0
    return (max_pos + prior if max_pos > 0 else 0.0, max_any + prior)


def detect_scene(
    image_bytes: bytes,
    filename: str = "scene.jpg",
    domain: Literal["auto", "industrial", "traffic"] = "auto",
    case_id: str | None = None,
    text: str | None = None,
) -> dict[str, Any]:
    """Run local YOLOv11 hazard/traffic detection, save annotated image, and return detections."""
    bgr_img = _decode_image(image_bytes)
    domains: list[Literal["industrial", "traffic"]] = (
        ["industrial", "traffic"] if domain == "auto" else [domain]
    )
    runs = [_run_domain(bgr_img, d, case_id) for d in domains]
    available_runs = [r for r in runs if r["available"]]

    out_name = f"{uuid4().hex}_annotated.jpg"
    out_path = settings.uploads_dir / out_name
    annotated_url = f"/uploads/{out_name}"

    if not available_runs:
        _save_annotated(bgr_img, out_path)
        errs = "; ".join(f"{r['domain']}: {r['error']}" for r in runs if r.get("error"))
        return {
            "available": False,
            "domain_requested": domain,
            "domain_used": None,
            "detections": [],
            "annotated_image_url": annotated_url,
            "model_name": None,
            "error": errs or "No YOLO models available",
        }

    if len(available_runs) == 1:
        chosen = available_runs[0]
    else:
        chosen = max(available_runs, key=lambda r: _domain_score(r, text))

    plotted = chosen["plotted"] if chosen.get("plotted") is not None else bgr_img
    _save_annotated(plotted, out_path)

    return {
        "available": True,
        "domain_requested": domain,
        "domain_used": chosen["domain"],
        "detections": chosen["detections"],
        "annotated_image_url": annotated_url,
        "model_name": chosen["model_name"],
        "error": None,
    }
