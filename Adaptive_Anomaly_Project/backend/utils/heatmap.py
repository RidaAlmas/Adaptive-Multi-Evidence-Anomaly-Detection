import base64
import cv2
import numpy as np
from PIL import Image
import io
from typing import Optional, Tuple, Sequence

def numpy_to_base64(image_np: np.ndarray, format="PNG") -> str:
    """Encodes an RGB or BGR numpy image to a base64 Data URL string."""
    if len(image_np.shape) == 2:
        pil_img = Image.fromarray(image_np)
    elif image_np.shape[2] == 3:
        pil_img = Image.fromarray(image_np)
    elif image_np.shape[2] == 4:
        pil_img = Image.fromarray(image_np, "RGBA")
    else:
        raise ValueError("Unsupported channel dimension")

    buffered = io.BytesIO()
    pil_img.save(buffered, format=format)
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{encoded}"

def generate_heatmap_and_overlay(
    original_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    product_roi: Optional[Sequence[int]] = None,
    defect_bbox: Optional[Sequence[int]] = None,
    grounding_label: Optional[str] = None,
    grounding_confidence: float = 0.0,
    prediction: str = "NORMAL",
    threshold: float = 0.5,
    alpha: float = 0.50
):
    """
    Generates:
    1. Colorized Jet Anomaly Heatmap
    2. Blended Heatmap Overlay on original image
    3. Fully Annotated Visual with:
       - Product bounding box
       - Real Defect bounding box (if detected by Grounding DINO)
       - Grounding label & confidence
       - Final decision badge (NORMAL / ANOMALY)
    
    Returns base64 data URIs and status.
    """
    h, w = original_rgb.shape[:2]

    # Ensure anomaly map matches original image size
    if anomaly_map.shape != (h, w):
        anomaly_map_resized = cv2.resize(anomaly_map, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        anomaly_map_resized = anomaly_map.copy()

    # Normalize anomaly map to [0, 1]
    norm_map = anomaly_map_resized.astype(np.float32)
    min_val = float(norm_map.min())
    max_val = float(norm_map.max())
    if max_val - min_val > 1e-6:
        norm_map = (norm_map - min_val) / (max_val - min_val)
    else:
        norm_map = np.zeros_like(norm_map)

    # Smooth map using Gaussian blur for clean gradient diffusion
    blurred_map = cv2.GaussianBlur(norm_map, (25, 25), 0)

    # Convert to 8-bit [0, 255]
    map_uint8 = np.uint8(255 * np.clip(blurred_map, 0.0, 1.0))

    # Apply JET colormap (returns BGR)
    heatmap_bgr = cv2.applyColorMap(map_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Create Alpha Blend Overlay
    orig_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(orig_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    # Annotated ROI + Heatmap
    annotated_bgr = overlay_bgr.copy()

    # 1. Draw Product ROI if provided
    if product_roi is not None and len(product_roi) == 4:
        px1, py1, px2, py2 = [int(round(c)) for c in product_roi]
        # Cyan / Emerald bounding box for product ROI
        cv2.rectangle(annotated_bgr, (px1, py1), (px2, py2), (230, 200, 30), 2)
        cv2.putText(
            annotated_bgr,
            "BOTTLE",
            (px1 + 8, max(24, py1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 200, 30),
            2,
            cv2.LINE_AA
        )

    # 2. Draw Real Defect Bounding Box ONLY IF multi-evidence confirms ANOMALY
    is_ano = "ANOMALY" in prediction.upper()
    has_defect_hotspot = False
    final_defect_box = None

    if is_ano and defect_bbox is not None and len(defect_bbox) == 4:
        has_defect_hotspot = True
        bx1, by1, bx2, by2 = [int(round(c)) for c in defect_bbox]
        final_defect_box = (bx1, by1, bx2, by2)
        
        # Red / Crimson bounding box for real defect
        cv2.rectangle(annotated_bgr, (bx1, by1), (bx2, by2), (40, 40, 240), 2)
        
        label_text = f"Defect: {grounding_label or 'surface defect'}"
        conf_text = f"Grounding: {grounding_confidence:.2f}"
        
        # Background box for text readability
        text_y1 = max(16, by1 - 32)
        cv2.rectangle(annotated_bgr, (bx1, text_y1), (bx1 + 220, text_y1 + 30), (10, 10, 20), -1)
        cv2.putText(
            annotated_bgr,
            label_text,
            (bx1 + 4, text_y1 + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        cv2.putText(
            annotated_bgr,
            conf_text,
            (bx1 + 4, text_y1 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 160, 255),
            1,
            cv2.LINE_AA
        )

    # 3. Decision Badge (Top Left)
    badge_color = (40, 40, 240) if is_ano else (50, 210, 90)
    decision_text = f"Decision: {'ANOMALY' if is_ano else 'NORMAL'}"
    cv2.rectangle(annotated_bgr, (14, 14), (230, 48), (15, 20, 30), -1)
    cv2.rectangle(annotated_bgr, (14, 14), (230, 48), badge_color, 2)
    cv2.putText(
        annotated_bgr,
        decision_text,
        (22, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        badge_color,
        2,
        cv2.LINE_AA
    )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    return {
        "original_base64": numpy_to_base64(original_rgb),
        "heatmap_base64": numpy_to_base64(heatmap_rgb),
        "overlay_base64": numpy_to_base64(overlay_rgb),
        "annotated_base64": numpy_to_base64(annotated_rgb),
        "has_defect_hotspot": has_defect_hotspot,
        "defect_bbox": final_defect_box
    }
