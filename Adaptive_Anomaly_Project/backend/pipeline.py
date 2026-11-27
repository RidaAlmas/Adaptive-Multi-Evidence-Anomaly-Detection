import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from typing import Dict, Any, Tuple, Optional, Union, List
import io

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from models.loader import ModelRegistry
from models.grounding_dino import GroundingDINODetector
from src.verification.normality_verifier import NormalityVerifier
from utils.heatmap import generate_heatmap_and_overlay


class AnomalyPipeline:
    """
    Production Multi-Modal Anomaly Pipeline:
      Image
        ↓
      Grounding DINO (Open-Vocabulary Localization)
        ↓
      Product ROI & Defect Candidate Bounding Box
        ↓
      DINOv2 Crop Feature Extraction (768-D)
        ↓
      Stage 2 Normality Verification:
        - FAISS Normal Memory-Bank Similarity (Cosine)
        - Normalising Flow Likelihood & Deviation (9-D PCA)
        - Subtractive Evidence Fusion & Calibrated Anomaly Score
        ↓
      NORMAL / ANOMALY Decision
    """

    def __init__(self, models_dir: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        memory_dir = os.path.join(base_dir, "data", "memory_bank")
        models_data_dir = os.path.join(base_dir, "data", "models")

        # Initialize NormalityVerifier (Stage 2)
        self.verifier = NormalityVerifier(
            memory_dir=memory_dir,
            models_dir=models_data_dir,
            decision_threshold=0.3550
        )
        self.device = self.verifier.device

        # Initialize Grounding DINO
        self.grounding = GroundingDINODetector(device=self.device)
        self.dinov2 = self.verifier.extractor

        self.feature_model = "facebook/dinov2-base"
        self.feature_dimension = 768

        # Legacy registry for status reporting
        self.registry = ModelRegistry(models_dir=models_dir)
        self.registry.calibrated_threshold = 0.3550

        print(f"[Pipeline] Stage 2 Anomaly Pipeline ready on {self.device}. Calibrated threshold: 0.3550")

    def detect_product_roi(self, image_rgb: np.ndarray, product_name: str = "Bottle") -> List[int]:
        """Grounding DINO Product ROI detection."""
        return self.grounding.detect_product_roi(image_rgb, product_name=product_name.lower())

    def predict(
        self,
        image_input: Any,
        product_name: str = "Bottle",
        decision_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end multi-evidence inference:
        1. Grounding DINO Object & Defect Localization
        2. DINOv2 768-D Crop Feature Extraction
        3. Normal Memory Bank Cosine Similarity
        4. Normalizing Flow Likelihood Deviation
        5. Calibrated Anomaly Score Fusion
        6. Explainable Decision (NORMAL / ANOMALY)
        """
        # Parse image input
        if isinstance(image_input, bytes):
            image_pil = Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, str):
            image_pil = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image_pil = image_input.copy().convert("RGB")
        elif isinstance(image_input, np.ndarray):
            image_pil = Image.fromarray(image_input).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        image_rgb = np.array(image_pil)
        orig_h, orig_w = image_rgb.shape[:2]
        effective_threshold = float(decision_threshold) if decision_threshold is not None else 0.3550
        self.verifier.decision_threshold = effective_threshold

        # ----------------------------------------------------
        # 1. GROUNDING DINO LOCALIZATION
        # ----------------------------------------------------
        product_box = self.detect_product_roi(image_rgb, product_name=product_name)

        diagnostic_prompts = [
            "surface defect",
            "damaged area",
            "abnormal region",
            "crack",
            "scratch",
            "broken area",
            "contamination"
        ]

        best_overall_box = None
        best_overall_score = 0.0
        best_overall_label = "None"
        all_boxes = []
        all_scores = []
        all_labels = []

        for pmt in diagnostic_prompts:
            res = self.grounding.detect(
                image_pil,
                prompts=pmt,
                box_threshold=0.25,
                text_threshold=0.15,
                is_product_query=False
            )
            box = res.get("best_box")
            sc = float(res.get("best_score", 0.0))
            if box:
                all_boxes.append(box)
                all_scores.append(sc)
                all_labels.append(res.get("best_label", pmt))
            if box and sc > best_overall_score:
                best_overall_box = box
                best_overall_score = sc
                best_overall_label = res.get("best_label", pmt)

        has_defect = best_overall_box is not None
        grounding_score = best_overall_score

        # ----------------------------------------------------
        # 2. STAGE 2 NORMALITY VERIFICATION
        # ----------------------------------------------------
        verif_res = self.verifier.verify_candidate_region(
            image_pil=image_pil,
            candidate_box=best_overall_box,
            grounding_score=best_overall_score,
            grounding_label=best_overall_label
        )

        detected = bool(verif_res["detected"])
        bounding_box = verif_res["box"]
        crop_size = verif_res["crop_size"]
        emb_dim = verif_res.get("embedding_dim", 768)
        flow_dim = verif_res.get("flow_input_dim", 9)
        nearest_normal = verif_res["nearest_memory_image"]
        mem_sim = verif_res["memory_similarity"]
        mem_dev = verif_res["memory_deviation"]
        flow_nll = verif_res["flow_nll"]
        flow_ll = verif_res["flow_log_likelihood"]
        flow_anom = verif_res["flow_anomaly_score"]
        calibrated_score = verif_res["combined_anomaly_score"]
        decision = verif_res["decision"]
        is_anomaly = (decision == "ANOMALY")
        contribs = verif_res.get("contributions", {})

        # Confidence percentage
        confidence_pct = round(calibrated_score * 100, 1) if is_anomaly else round((1.0 - calibrated_score) * 100, 1)

        # ----------------------------------------------------
        # 3. SPATIAL HEATMAP & VISUALIZATION
        # ----------------------------------------------------
        full_anomaly_map = np.zeros((orig_h, orig_w), dtype=np.float32)
        if detected and bounding_box:
            bx1, by1, bx2, by2 = bounding_box
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            rw, rh = max(10, (bx2 - bx1) // 2), max(10, (by2 - by1) // 2)
            y_coords, x_coords = np.ogrid[:orig_h, :orig_w]
            dist_sq = ((x_coords - cx) / rw) ** 2 + ((y_coords - cy) / rh) ** 2
            defect_gaussian = np.exp(-0.5 * dist_sq).astype(np.float32)
            full_anomaly_map = float(calibrated_score) * defect_gaussian
        else:
            px1, py1, px2, py2 = product_box
            full_anomaly_map[py1:py2, px1:px2] = float(calibrated_score) * 0.2

        visualizations = generate_heatmap_and_overlay(
            original_rgb=image_rgb,
            anomaly_map=full_anomaly_map,
            product_roi=product_box,
            defect_bbox=bounding_box,
            grounding_label=best_overall_label,
            grounding_confidence=grounding_score,
            prediction=decision,
            threshold=effective_threshold
        )

        return {
            # Core Requirement 12 Fields:
            "detected": detected,
            "grounding_score": round(grounding_score, 4),
            "bounding_box": bounding_box,
            "nearest_normal_image": nearest_normal,
            "memory_similarity": round(mem_sim, 4),
            "memory_deviation": round(mem_dev, 4),
            "flow_nll": round(flow_nll, 4),
            "flow_anomaly_score": round(flow_anom, 4),
            "calibrated_anomaly_score": round(calibrated_score, 4),
            "threshold": round(effective_threshold, 4),
            "decision": decision,

            # Full Stage 2 Verification Details:
            "crop_size": crop_size,
            "embedding_dimension": emb_dim,
            "flow_input_dimension": flow_dim,
            "flow_log_likelihood": round(flow_ll, 4),
            "contributions": contribs,
            "normality_verification": verif_res,

            # System & Compatibility Fields:
            "prediction": decision,
            "is_anomaly": is_anomaly,
            "confidence": confidence_pct,
            "product": product_name,
            "fusion_score": round(calibrated_score, 4),
            "decision_threshold": round(effective_threshold, 4),
            "product_box": product_box,
            "product_roi": product_box,
            "defect_box": bounding_box,
            "defect_bbox": bounding_box,
            "has_defect_hotspot": visualizations["has_defect_hotspot"],
            "evidence": {
                "memory": round(mem_dev, 4),
                "flow": round(flow_anom, 4),
                "grounding": round(grounding_score, 4),
                "localization": round(grounding_score, 4)
            },
            "raw_evidence": {
                "memory": round(mem_dev, 4),
                "flow": round(flow_anom, 4),
                "grounding": round(grounding_score, 4),
                "localization": round(grounding_score, 4)
            },
            "raw_metrics": {
                "dinov2_feature_shape": [emb_dim],
                "pca_feature_shape": [1, flow_dim],
                "memory_distance": round(mem_dev, 4),
                "flow_nll": round(flow_nll, 4)
            },
            "grounding_detections": {
                "boxes": all_boxes,
                "scores": [round(s, 4) for s in all_scores],
                "labels": all_labels,
                "best_box": bounding_box,
                "best_score": round(grounding_score, 4)
            },
            "feature_extractor": {
                "model": self.feature_model,
                "dimension": self.feature_dimension
            },
            "images": {
                "original": visualizations["original_base64"],
                "heatmap": visualizations["heatmap_base64"],
                "overlay": visualizations["overlay_base64"],
                "annotated": visualizations["annotated_base64"]
            },
            "system_mode": "Stage 2 Verified",
            "device": str(self.device)
        }

    def debug_grounding(
        self,
        image_path: str,
        prompt: Optional[Union[str, List[str]]] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Runs independent Grounding DINO debugging & localization verification."""
        return self.grounding.debug_detect(
            image_path=image_path,
            prompt=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            output_dir=output_dir
        )
