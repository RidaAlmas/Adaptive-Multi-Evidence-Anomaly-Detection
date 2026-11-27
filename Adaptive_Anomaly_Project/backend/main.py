import os
import glob
import json
import hashlib
from datetime import datetime
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import io
import cv2
import numpy as np

from pipeline import AnomalyPipeline
from utils.heatmap import numpy_to_base64
from utils.evidence import DEFAULT_DECISION_THRESHOLD
from database import (
    init_database,
    save_prediction,
    get_predictions,
    get_statistics,
    save_adaptive_update,
    get_adaptive_updates
)

app = FastAPI(
    title="Industrial Anomaly Detection API",
    description="Multi-Evidence Industrial Anomaly Detection System with SQLite Persistence",
    version="2.0.0"
)

# Initialize SQLite database
init_database()

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = PROJECT_ROOT
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "data", "samples")

pipeline = AnomalyPipeline(models_dir=MODELS_DIR)

@app.get("/")
def read_root():
    return {
        "system": "Industrial Anomaly Detection System",
        "status": "online",
        "version": "2.0.0",
        "weights": {
            "memory": 0.40,
            "flow": 0.35,
            "grounding": 0.25
        },
        "endpoints": [
            "/predict",
            "/predict/sample/{name}",
            "/samples",
            "/status",
            "/adaptive/status",
            "/diagnostic/grounding/{sample_name}",
            "/diagnostic/grounding",
            "/debug/grounding/{sample_name}",
            "/debug/grounding",
            "/database/test",
            "/database/predictions",
            "/database/statistics",
            "/database/adaptive-updates"
        ]
    }

@app.get("/status")
def get_system_status():
    """Returns runtime model diagnostics and hardware status."""
    return {
        "status": "ready",
        "device": str(pipeline.device),
        "models_dir": MODELS_DIR,
        "models": pipeline.registry.get_status(),
        "weights": {
            "memory": 0.40,
            "flow": 0.35,
            "grounding": 0.25
        }
    }

@app.get("/adaptive/status")
def get_adaptive_status():
    """Returns online memory bank status, drift score, and prototype statistics."""
    reg = pipeline.registry
    status = reg.get_status()
    return {
        "adaptive_mode": "Online Lifelong Adaptation",
        "drift_index": status["drift_index"],
        "drift_threshold": 0.150,
        "is_drift_normal": status["drift_index"] < 0.150,
        "base_prototypes": status["base_prototype_count"],
        "adaptive_prototypes": status["adaptive_prototype_count"],
        "prototypes_added": status["adaptive_prototype_count"] - status["base_prototype_count"],
        "online_updates_count": status["online_updates"],
        "adaptation_history": reg.adaptive_history[-10:],
        "memory_status": "Healthy & Calibrated"
    }

@app.get("/database/test")
def database_test():
    """Database connectivity test endpoint."""
    stats = get_statistics()
    return {
        "database": "connected",
        "status": "healthy",
        "statistics": stats
    }

@app.get("/database/predictions")
def database_predictions(limit: int = 50):
    """Retrieves recent prediction history from SQLite."""
    predictions = get_predictions(limit)
    return {
        "count": len(predictions),
        "predictions": predictions
    }

@app.get("/database/statistics")
def database_statistics():
    """Retrieves aggregated prediction metrics and defect counts."""
    return get_statistics()

@app.get("/database/adaptive-updates")
def database_adaptive_updates(limit: int = 50):
    """Retrieves historical online continual adaptation events."""
    updates = get_adaptive_updates(limit)
    return {
        "count": len(updates),
        "updates": updates
    }

@app.get("/samples")
def get_sample_images():
    """Returns metadata and base64 previews for 1-click testing."""
    sample_files = {
        "good_bottle.png": {
            "id": "good_bottle.png",
            "name": "Standard Bottle (Normal)",
            "expected": "NORMAL",
            "type": "Defect Free",
            "description": "Nominal reference bottle with intact surface and contours."
        },
        "broken_large_bottle.png": {
            "id": "broken_large_bottle.png",
            "name": "Bottle (Large Fracture)",
            "expected": "ANOMALY DETECTED",
            "type": "Structural Fracture",
            "description": "Severe fracture defect spanning the central bottle wall."
        },
        "broken_small_bottle.png": {
            "id": "broken_small_bottle.png",
            "name": "Bottle (Small Chip)",
            "expected": "ANOMALY DETECTED",
            "type": "Surface Chip",
            "description": "Localized edge chip on bottom rim contour."
        },
        "contamination_bottle.png": {
            "id": "contamination_bottle.png",
            "name": "Bottle (Contamination)",
            "expected": "ANOMALY DETECTED",
            "type": "Surface Contamination",
            "description": "Foreign substance contamination and surface discoloration."
        }
    }

    results = []
    for filename, meta in sample_files.items():
        filepath = os.path.join(SAMPLES_DIR, filename)
        if os.path.exists(filepath):
            img = cv2.imread(filepath)
            h, w = img.shape[:2]
            thumb = cv2.resize(img, (120, int(120 * h / w)))
            b64 = numpy_to_base64(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
            results.append({
                **meta,
                "thumbnail": b64
            })
    return results

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    product: str = Form("Bottle"),
    threshold: Optional[float] = Form(None)
):
    """
    Analyzes an uploaded product image using the Multi-Evidence ML pipeline:
    - Memory Bank (0.40)
    - Normalizing Flow (0.35)
    - Grounding DINO / Localization (0.25)
    And persists every prediction to the SQLite database.
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        image_hash = hashlib.sha256(contents).hexdigest()
        image_pil = Image.open(io.BytesIO(contents)).convert("RGB")
        image_size = list(image_pil.size)

        calib_thresh = float(threshold) if threshold is not None else 0.3550
        result = pipeline.predict(
            image_input=image_pil,
            product_name=product,
            decision_threshold=calib_thresh
        )

        # Database record extraction & persistence
        fusion_score = float(result.get("fusion_score", 0.0))
        is_anomaly = result.get(
            "is_anomaly",
            fusion_score >= calib_thresh
        )
        prediction = "ANOMALY" if is_anomaly else "NORMAL"
        raw_evidence = result.get("raw_evidence", {})

        gd_info = result.get("grounding_detections", {})
        grounding_boxes = [list(box) for box in gd_info.get("boxes", [])]
        grounding_scores = [float(s) for s in gd_info.get("scores", [])]
        grounding_labels = [str(l) for l in gd_info.get("labels", [])]
        best_defect_box = [int(round(c)) for c in result.get("defect_box")] if result.get("defect_box") else None
        best_defect_score = float(gd_info.get("best_score", 0.0))

        raw_metrics = result.get("raw_metrics", {})
        dinov2_feature_shape = raw_metrics.get("dinov2_feature_shape", [768])
        pca_feature_shape = raw_metrics.get("pca_feature_shape", [1, 64])
        memory_distance = float(raw_metrics.get("memory_distance", 0.0))
        flow_nll = float(raw_metrics.get("flow_nll", 0.0))

        grounding_evidence = float(raw_evidence.get("grounding", 0.0))
        localization_evidence = float(raw_evidence.get("localization", grounding_evidence))

        # Print debug logging
        print("[Stage1 DEBUG]", flush=True)
        print(f"filename = {file.filename}", flush=True)
        print(f"image_hash = {image_hash}", flush=True)
        print(f"image_dimensions = {image_size}", flush=True)

        print("[Stage1 DEBUG]", flush=True)
        print(f"grounding_boxes = {grounding_boxes}", flush=True)
        print(f"grounding_scores = {grounding_scores}", flush=True)
        print(f"grounding_labels = {grounding_labels}", flush=True)
        print(f"selected_defect_box = {best_defect_box}", flush=True)
        print(f"best_defect_box = {best_defect_box}", flush=True)
        print(f"best_defect_score = {best_defect_score}", flush=True)

        print("[Stage1 DEBUG]", flush=True)
        print(f"dinov2_feature_shape = {dinov2_feature_shape}", flush=True)
        print(f"pca_feature_shape = {pca_feature_shape}", flush=True)
        print(f"memory_distance = {memory_distance}", flush=True)
        print(f"flow_nll = {flow_nll}", flush=True)
        print(f"grounding_evidence = {grounding_evidence}", flush=True)
        print(f"localization_evidence = {localization_evidence}", flush=True)
        print(f"fusion_score = {fusion_score}", flush=True)
        print(f"final_fusion_score = {fusion_score}", flush=True)
        print(f"adaptive_threshold = {calib_thresh}", flush=True)
        print(f"final_prediction = {prediction}", flush=True)

        result["debug"] = {
            "filename": file.filename,
            "image_hash": image_hash,
            "image_size": image_size,
            "grounding_boxes": grounding_boxes,
            "best_defect_box": best_defect_box
        }

        db_record = {
            "timestamp": datetime.now().isoformat(),
            "filename": file.filename,
            "product": product,
            "prediction": prediction,
            "is_anomaly": int(is_anomaly),
            "fusion_score": float(fusion_score),
            "decision_threshold": float(calib_thresh),
            "confidence": float(result.get("confidence", 0.0)),
            "memory_evidence": float(raw_evidence.get("memory", 0.0)),
            "flow_evidence": float(raw_evidence.get("flow", 0.0)),
            "grounding_evidence": float(raw_evidence.get("grounding", raw_evidence.get("localization", 0.0))),
            "has_defect_hotspot": int(bool(result.get("has_defect_hotspot", False))),
            "defect_bbox": str(result.get("defect_bbox")) if result.get("defect_bbox") else None,
            "system_mode": result.get("system_mode", "standard"),
            "device": result.get("device", "cpu")
        }
        db_id = save_prediction(db_record)
        result["db_id"] = db_id

        # Record adaptive update if adaptation was triggered
        if not is_anomaly and result.get("confidence", 0.0) > 88:
            if pipeline.registry.adaptive_history:
                save_adaptive_update(pipeline.registry.adaptive_history[-1])

        return JSONResponse(content=result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/sample/{sample_name}")
async def predict_sample(
    sample_name: str,
    request: Request,
    product: Optional[str] = None,
    threshold: Optional[float] = None
):
    """
    Direct sample inference endpoint that guarantees independent processing:
    1. Explicitly resolves sample_name within data/samples/bottle/{sample_name}
    2. Opens a fresh PIL Image object with no caching or reuse
    3. Executes the full Stage-1 pipeline: Grounding DINO -> DINOv2 -> PCA -> Memory & Flow -> Fusion
    4. Logs detailed debug metrics to stdout with flush=True
    5. Returns compatible response including 'debug' metadata
    """
    # 1. Resolve product & threshold parameters from Query, Form, or JSON
    resolved_product = product
    resolved_threshold = threshold
    content_type = request.headers.get("content-type", "")
    if "form" in content_type or "multipart" in content_type:
        try:
            form = await request.form()
            if "product" in form and form["product"]:
                resolved_product = str(form["product"])
            if "threshold" in form and form["threshold"]:
                try:
                    resolved_threshold = float(form["threshold"])
                except (ValueError, TypeError):
                    pass
        except Exception:
            pass
    elif "json" in content_type:
        try:
            body = await request.json()
            if isinstance(body, dict):
                if "product" in body and body["product"]:
                    resolved_product = str(body["product"])
                if "threshold" in body and body["threshold"]:
                    try:
                        resolved_threshold = float(body["threshold"])
                    except (ValueError, TypeError):
                        pass
        except Exception:
            pass

    if not resolved_product:
        resolved_product = "Bottle"

    # 2. Explicitly resolve requested sample file
    sample_path = os.path.join(
        PROJECT_ROOT,
        "data",
        "samples",
        "bottle",
        sample_name
    )

    if not os.path.isfile(sample_path):
        alt_path = os.path.join(PROJECT_ROOT, "data", "samples", sample_name)
        if os.path.isfile(alt_path):
            sample_path = alt_path
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Sample image not found: {sample_name}"
            )

    # 3. Read image file and compute SHA256 image_hash
    file_size = os.path.getsize(sample_path)
    with open(sample_path, "rb") as f_in:
        f_bytes = f_in.read()
    image_hash = hashlib.sha256(f_bytes).hexdigest()

    # 4. Open fresh PIL image
    image = Image.open(sample_path).convert("RGB")
    image_size = list(image.size)

    try:
        calib_thresh = float(resolved_threshold) if resolved_threshold is not None else 0.3550
        result = pipeline.predict(
            image_input=image,
            product_name=resolved_product,
            decision_threshold=calib_thresh
        )

        # Database record extraction & persistence
        fusion_score = float(result.get("fusion_score", 0.0))
        is_anomaly = result.get(
            "is_anomaly",
            fusion_score >= calib_thresh
        )
        prediction = "ANOMALY" if is_anomaly else "NORMAL"
        raw_evidence = result.get("raw_evidence", {})

        gd_info = result.get("grounding_detections", {})
        grounding_boxes = [list(box) for box in gd_info.get("boxes", [])]
        grounding_scores = [float(s) for s in gd_info.get("scores", [])]
        grounding_labels = [str(l) for l in gd_info.get("labels", [])]
        best_defect_box = [int(round(c)) for c in result.get("defect_box")] if result.get("defect_box") else None
        best_defect_score = float(gd_info.get("best_score", 0.0))

        raw_metrics = result.get("raw_metrics", {})
        dinov2_feature_shape = raw_metrics.get("dinov2_feature_shape", [768])
        pca_feature_shape = raw_metrics.get("pca_feature_shape", [1, 64])
        memory_distance = float(raw_metrics.get("memory_distance", 0.0))
        flow_nll = float(raw_metrics.get("flow_nll", 0.0))

        grounding_evidence = float(raw_evidence.get("grounding", 0.0))
        localization_evidence = float(raw_evidence.get("localization", grounding_evidence))

        # ==================================================
        # TEMPORARY DEBUG INFORMATION (EXACT FORMAT REQUIRED)
        # ==================================================
        print("[Stage1 DEBUG]", flush=True)
        print(f"sample_name = {sample_name}", flush=True)
        print(f"sample_path = {sample_path}", flush=True)
        print(f"file_exists = {os.path.isfile(sample_path)}", flush=True)
        print(f"file_size = {file_size}", flush=True)
        print(f"image_size = {image_size}", flush=True)
        print(f"image_hash = {image_hash}", flush=True)

        print("[Stage1 DEBUG]", flush=True)
        print(f"grounding_boxes = {grounding_boxes}", flush=True)
        print(f"grounding_scores = {grounding_scores}", flush=True)
        print(f"grounding_labels = {grounding_labels}", flush=True)
        print(f"best_defect_box = {best_defect_box}", flush=True)
        print(f"best_defect_score = {best_defect_score}", flush=True)

        print("[Stage1 DEBUG]", flush=True)
        print(f"dinov2_feature_shape = {dinov2_feature_shape}", flush=True)
        print(f"pca_feature_shape = {pca_feature_shape}", flush=True)
        print(f"memory_distance = {memory_distance}", flush=True)
        print(f"flow_nll = {flow_nll}", flush=True)
        print(f"grounding_evidence = {grounding_evidence}", flush=True)
        print(f"localization_evidence = {localization_evidence}", flush=True)
        print(f"fusion_score = {fusion_score}", flush=True)
        print(f"adaptive_threshold = {calib_thresh}", flush=True)
        print(f"final_prediction = {prediction}", flush=True)

        # Attach debug dictionary into result payload for frontend/Swagger
        result["debug"] = {
            "sample_name": sample_name,
            "image_hash": image_hash,
            "image_size": image_size,
            "grounding_boxes": grounding_boxes,
            "best_defect_box": best_defect_box
        }

        db_record = {
            "timestamp": datetime.now().isoformat(),
            "filename": sample_name,
            "product": resolved_product,
            "prediction": prediction,
            "is_anomaly": int(is_anomaly),
            "fusion_score": float(fusion_score),
            "decision_threshold": float(calib_thresh),
            "confidence": float(result.get("confidence", 0.0)),
            "memory_evidence": float(raw_evidence.get("memory", 0.0)),
            "flow_evidence": float(raw_evidence.get("flow", 0.0)),
            "grounding_evidence": float(raw_evidence.get("grounding", raw_evidence.get("localization", 0.0))),
            "has_defect_hotspot": int(bool(result.get("has_defect_hotspot", False))),
            "defect_bbox": str(result.get("defect_bbox")) if result.get("defect_bbox") else None,
            "system_mode": result.get("system_mode", "standard"),
            "device": result.get("device", "cpu")
        }
        db_id = save_prediction(db_record)
        result["db_id"] = db_id

        # Record adaptive update if adaptation was triggered
        if not is_anomaly and result.get("confidence", 0.0) > 88:
            if pipeline.registry.adaptive_history:
                save_adaptive_update(pipeline.registry.adaptive_history[-1])

        return JSONResponse(content=result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predict/sample/{sample_name}", include_in_schema=False)
async def predict_sample_get(
    sample_name: str,
    request: Request,
    product: Optional[str] = None,
    threshold: Optional[float] = None
):
    """GET alias for predict_sample."""
    return await predict_sample(sample_name, request, product, threshold)

# ==============================================================================
# Dedicated Grounding DINO Diagnostic & Testing Endpoints
# ==============================================================================
DEFAULT_DIAGNOSTIC_PROMPTS = [
    "surface defect",
    "damaged area",
    "abnormal region",
    "crack",
    "scratch",
    "broken area",
    "contamination"
]

def run_grounding_diagnostic_core(
    pil_img: Image.Image,
    image_name: str,
    prompts: Optional[List[str]] = None,
    box_threshold: float = 0.28,
    text_threshold: float = 0.20,
    save_visualization: bool = True
) -> dict:
    """
    Executes Grounding DINO independently across individual defect prompts.
    Does NOT combine prompts initially, returns detections per prompt,
    computes bounding box metrics, and avoids falling back to product ROI.
    """
    if not prompts:
        prompts = DEFAULT_DIAGNOSTIC_PROMPTS

    orig_w, orig_h = pil_img.size
    image_area = orig_w * orig_h

    vis_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR) if save_visualization else None

    prompt_results = []
    best_overall_box = None
    best_overall_score = -1.0
    best_overall_label = None
    best_overall_prompt = None

    colors = [
        (0, 0, 255),    # Red
        (0, 165, 255),  # Orange
        (0, 255, 255),  # Yellow
        (255, 0, 255),  # Magenta
        (255, 255, 0),  # Cyan
        (0, 255, 0),    # Green
        (255, 128, 0)   # Blue
    ]

    for idx, prompt in enumerate(prompts):
        res = pipeline.grounding.detect(
            image=pil_img,
            prompts=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            is_product_query=False
        )

        boxes = res.get("boxes", [])
        scores = res.get("scores", [])
        labels = res.get("labels", [])
        best_box = res.get("best_box")
        best_score = float(res.get("best_score", 0.0))
        best_label = res.get("best_label", "") if best_box else "NO_DEFECT_DETECTION"

        print("[GROUNDING TEST]", flush=True)
        print(f"Image: {image_name}", flush=True)
        print(f"Prompt: {prompt}", flush=True)
        print(f"Number of detections: {len(boxes)}", flush=True)
        print(f"Best box: {best_box if best_box else 'NO_DEFECT_DETECTION'}", flush=True)
        print(f"Best score: {best_score:.4f}", flush=True)
        print(f"Best label: {best_label}", flush=True)

        prompt_res = {
            "prompt": prompt,
            "num_detections": len(boxes),
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "best_box": best_box,
            "best_score": best_score,
            "best_label": best_label,
            "detection": "DEFECT_FOUND" if best_box else "NO_DEFECT_DETECTION"
        }
        prompt_results.append(prompt_res)

        if best_box and best_score > best_overall_score:
            best_overall_score = best_score
            best_overall_box = best_box
            best_overall_label = best_label
            best_overall_prompt = prompt

        if vis_img is not None and boxes:
            color = colors[idx % len(colors)]
            for b, s, l in zip(boxes, scores, labels):
                bx1, by1, bx2, by2 = [int(round(c)) for c in b]
                cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), color, 2)
                tag = f"{prompt}: {s:.2f}"
                cv2.putText(vis_img, tag, (bx1 + 4, max(20, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    print("--- Final Defect Box Summary ---", flush=True)
    if best_overall_box:
        x1, y1, x2, y2 = best_overall_box
        box_width = x2 - x1
        box_height = y2 - y1
        box_area = box_width * box_height
        box_area_ratio = round(box_area / image_area, 4)
        print(f"x1, y1, x2, y2: {x1}, {y1}, {x2}, {y2}", flush=True)
        print(f"box_width: {box_width}", flush=True)
        print(f"box_height: {box_height}", flush=True)
        print(f"box_area: {box_area}", flush=True)
        print(f"image_area: {image_area}", flush=True)
        print(f"box_area_ratio: {box_area_ratio}", flush=True)
        print(f"best_score: {best_overall_score:.4f}", flush=True)
        print(f"best_prompt: {best_overall_prompt}", flush=True)
        final_defect_metrics = {
            "status": "DEFECT_DETECTED",
            "box": [x1, y1, x2, y2],
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "box_width": box_width,
            "box_height": box_height,
            "box_area": box_area,
            "image_area": image_area,
            "box_area_ratio": box_area_ratio,
            "score": round(best_overall_score, 4),
            "label": best_overall_label,
            "prompt": best_overall_prompt
        }
        if vis_img is not None:
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(vis_img, f"BEST: {best_overall_prompt} ({best_overall_score:.2f})", (x1, max(35, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        print("x1, y1, x2, y2: NO_DEFECT_DETECTION", flush=True)
        final_defect_metrics = {
            "status": "NO_DEFECT_DETECTION",
            "box": None,
            "score": 0.0,
            "label": "NO_DEFECT_DETECTION",
            "prompt": None
        }
        if vis_img is not None:
            cv2.putText(vis_img, "NO_DEFECT_DETECTION", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2, cv2.LINE_AA)

    visualization_path = None
    if vis_img is not None and save_visualization:
        results_dir = os.path.join(PROJECT_ROOT, "data", "results", "grounding")
        os.makedirs(results_dir, exist_ok=True)
        base_stem = os.path.splitext(os.path.basename(image_name))[0]
        suffix = "_diagnostic.png" if box_threshold < 0.20 else ".png"
        out_filename = f"{base_stem}_grounding{suffix}"
        out_path = os.path.join(results_dir, out_filename)
        cv2.imwrite(out_path, vis_img)
        visualization_path = out_path

    return {
        "image": image_name,
        "image_size": [orig_w, orig_h],
        "image_area": image_area,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
        "prompts_tested": prompt_results,
        "final_defect_box": final_defect_metrics,
        "visualization_file": visualization_path
    }

@app.get("/diagnostic/grounding/{sample_name}")
async def diagnostic_grounding_sample_get(
    sample_name: str,
    box_threshold: float = 0.28,
    text_threshold: float = 0.20,
    save_visualization: bool = True
):
    """GET Grounding DINO diagnostic test for a sample image across defect prompts."""
    return await diagnostic_grounding_sample_post(
        sample_name=sample_name,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        save_visualization=save_visualization
    )

@app.post("/diagnostic/grounding/{sample_name}")
async def diagnostic_grounding_sample_post(
    sample_name: str,
    box_threshold: float = 0.28,
    text_threshold: float = 0.20,
    save_visualization: bool = True
):
    """Runs Grounding DINO defect localization diagnostic on a sample image."""
    sample_path = os.path.join(PROJECT_ROOT, "data", "samples", "bottle", sample_name)
    if not os.path.isfile(sample_path):
        sample_path = os.path.join(PROJECT_ROOT, "data", "samples", sample_name)
    if not os.path.isfile(sample_path):
        raise HTTPException(status_code=404, detail=f"Sample file '{sample_name}' not found")

    pil_img = Image.open(sample_path).convert("RGB")
    res = run_grounding_diagnostic_core(
        pil_img=pil_img,
        image_name=sample_name,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        save_visualization=save_visualization
    )
    return JSONResponse(content=res)

@app.post("/diagnostic/grounding")
async def diagnostic_grounding_upload(
    file: UploadFile = File(...),
    box_threshold: float = 0.28,
    text_threshold: float = 0.20,
    save_visualization: bool = True
):
    """Runs Grounding DINO defect localization diagnostic on an uploaded image file."""
    contents = await file.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    res = run_grounding_diagnostic_core(
        pil_img=pil_img,
        image_name=file.filename or "uploaded_image.png",
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        save_visualization=save_visualization
    )
    return JSONResponse(content=res)

# ==============================================================================
# Dedicated Grounding DINO Debugging Capability & Endpoints
# ==============================================================================
@app.get("/debug/grounding/{sample_name}")
async def debug_grounding_sample_get(
    sample_name: str,
    prompt: Optional[str] = None,
    box_threshold: Optional[float] = None,
    text_threshold: Optional[float] = None
):
    """GET Grounding DINO debug info and visualization for a sample image."""
    return await debug_grounding_sample_post(
        sample_name=sample_name,
        prompt=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold
    )

@app.post("/debug/grounding/{sample_name}")
async def debug_grounding_sample_post(
    sample_name: str,
    prompt: Optional[str] = None,
    box_threshold: Optional[float] = None,
    text_threshold: Optional[float] = None
):
    """
    Dedicated Grounding DINO debug endpoint for localization verification.
    Returns:
    1. original_image_path
    2. image_width & image_height
    3. prompt used
    4. all detected bounding boxes
    5. all grounding confidence scores
    6. all grounding labels
    7. best bounding box
    8. best grounding confidence
    9. whether the best detection passed the Grounding DINO detection threshold
    And saves visualization image in data/debug_outputs/.
    """
    sample_path = os.path.join(PROJECT_ROOT, "data", "samples", "bottle", sample_name)
    if not os.path.isfile(sample_path):
        sample_path = os.path.join(PROJECT_ROOT, "data", "samples", sample_name)
    if not os.path.isfile(sample_path):
        raise HTTPException(status_code=404, detail=f"Sample file '{sample_name}' not found")

    res = pipeline.debug_grounding(
        image_path=sample_path,
        prompt=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold
    )
    return JSONResponse(content=res)

@app.post("/debug/grounding")
async def debug_grounding_upload(
    file: UploadFile = File(...),
    prompt: Optional[str] = None,
    box_threshold: Optional[float] = None,
    text_threshold: Optional[float] = None
):
    """Dedicated Grounding DINO debug endpoint for uploaded images."""
    temp_dir = os.path.join(PROJECT_ROOT, "data", "debug_outputs", "uploads")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, file.filename or "uploaded.png")
    contents = await file.read()
    with open(temp_path, "wb") as f:
        f.write(contents)

    res = pipeline.debug_grounding(
        image_path=temp_path,
        prompt=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold
    )
    return JSONResponse(content=res)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
