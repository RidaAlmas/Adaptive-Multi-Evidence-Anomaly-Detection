import os
import json
from typing import Dict, List, Tuple, Optional

# Multi-Evidence Fusion Weights (Research Architecture)
WEIGHT_MEMORY = 0.40
WEIGHT_FLOW = 0.35
WEIGHT_GROUNDING = 0.25

# Load calibrated threshold if available
DEFAULT_DECISION_THRESHOLD = 0.60
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
_THRESH_FILE = os.path.join(_MODELS_DIR, "bottle_threshold.json")
if os.path.exists(_THRESH_FILE):
    try:
        with open(_THRESH_FILE, "r") as f:
            _data = json.load(f)
            DEFAULT_DECISION_THRESHOLD = float(_data.get("calibrated_threshold", 0.60))
    except Exception:
        pass

def compute_evidence_fusion(
    memory_score: float,
    flow_score: float,
    localization_score: float,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
    product_name: str = "Bottle"
) -> Dict:
    """
    Computes weighted fusion score and explainable decision breakdown.
    
    Research Fusion Formula:
      S_final = 0.40 * S_memory + 0.35 * S_flow + 0.25 * S_grounding
      
    Strictly independent evidence sources with no artificial boosting.
    """
    # Clamp inputs to [0.0, 1.0]
    mem_norm = max(0.0, min(1.0, float(memory_score)))
    flow_norm = max(0.0, min(1.0, float(flow_score)))
    loc_norm = max(0.0, min(1.0, float(localization_score)))

    # Pure weighted linear fusion
    fusion_score = round(
        WEIGHT_MEMORY * mem_norm +
        WEIGHT_FLOW * flow_norm +
        WEIGHT_GROUNDING * loc_norm,
        4
    )

    is_anomaly = fusion_score >= decision_threshold

    # Formulate explainable justifications
    explanations: List[str] = []
    if is_anomaly:
        prediction_label = "ANOMALY DETECTED"
        confidence_pct = round(fusion_score * 100, 1)
        defect_label = "Anomalous Region"

        if mem_norm > 0.6:
            explanations.append(f"Visual feature differs significantly from normal DINOv2 memory bank ({mem_norm*100:.1f}% divergence)")
        else:
            explanations.append(f"Visual feature exhibits moderate drift from DINOv2 normal prototypes ({mem_norm*100:.1f}%)")

        if flow_norm > 0.5:
            explanations.append(f"Normalizing flow indicates abnormality with low probability density ({flow_norm*100:.1f}%)")
        else:
            explanations.append(f"Normalizing flow manifold displays borderline variance ({flow_norm*100:.1f}%)")

        if loc_norm > 0.25:
            explanations.append(f"Grounding DINO confirms localized surface defect signature ({loc_norm*100:.1f}% confidence)")
        else:
            explanations.append(f"Grounding DINO indicates structural/surface irregularity ({loc_norm*100:.1f}%)")

        explanations.append(f"Multi-evidence fusion score ({fusion_score:.4f}) exceeded calibrated threshold ({decision_threshold:.4f})")
    else:
        prediction_label = "NORMAL"
        confidence_pct = round((1.0 - fusion_score) * 100, 1)
        defect_label = "None (Defect Free)"

        explanations.append(f"DINOv2 visual features match normal memory bank closely (Distance score: {mem_norm:.4f})")
        explanations.append(f"Normalizing flow likelihood confirms nominal manifold density (Flow score: {flow_norm:.4f})")
        if loc_norm == 0.0:
            explanations.append("Grounding DINO detected zero surface defects or abnormal regions (Grounding score: 0.0)")
        else:
            explanations.append(f"Grounding DINO detected no significant defect candidate above threshold (Grounding score: {loc_norm:.4f})")
        explanations.append(f"Fusion score ({fusion_score:.4f}) safely below calibrated threshold ({decision_threshold:.4f})")

    return {
        "prediction": prediction_label,
        "is_anomaly": is_anomaly,
        "confidence": confidence_pct,
        "product": product_name,
        "defect_type": defect_label,
        "fusion_score": fusion_score,
        "decision_threshold": decision_threshold,
        "weights": {
            "memory": WEIGHT_MEMORY,
            "flow": WEIGHT_FLOW,
            "grounding": WEIGHT_GROUNDING
        },
        "evidence": {
            "memory": round(mem_norm, 4),
            "flow": round(flow_norm, 4),
            "grounding": round(loc_norm, 4),
            "localization": round(loc_norm, 4)  # Backward compatibility
        },
        "raw_evidence": {
            "memory": mem_norm,
            "flow": flow_norm,
            "grounding": loc_norm,
            "localization": loc_norm
        },
        "explanations": explanations
    }
