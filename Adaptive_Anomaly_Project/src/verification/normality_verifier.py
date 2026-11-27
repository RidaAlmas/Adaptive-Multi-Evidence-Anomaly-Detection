"""
Multi-Modal Normality Verification Module
Stage 2: Core verifier evaluating candidate defect regions against
1) Normal Product Memory Bank (FAISS Cosine Similarity)
2) Normalising Flow (RealNVP Likelihood Deviation)
3) Grounding DINO Localization Confidence
"""

import os
import sys
import json
import pickle
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(os.path.dirname(current_dir))
backend_dir = os.path.join(project_dir, "backend")
for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.features.dinov2_extractor import DINOv2Extractor
from src.memory.faiss_memory import FAISSMemory
# pyrefly: ignore [missing-import]
from models.loader import SimpleNormalizingFlow


class NormalityVerifier:
    """
    Executes Multi-Modal Normality Verification for Stage 2.
    """

    def __init__(
        self,
        memory_dir: Optional[str] = None,
        models_dir: Optional[str] = None,
        weights: Optional[Tuple[float, float, float]] = None,
        decision_threshold: float = 0.355,
        device: str = "auto"
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        self.memory_dir = memory_dir or os.path.join(base_dir, "data", "memory_bank")
        self.models_dir = models_dir or os.path.join(base_dir, "data", "models")

        # Configurable weights: w1 (grounding evidence), w2 (memory normality reduction), w3 (flow anomaly)
        self.weights = weights or (0.65, 0.20, 0.15)
        self.decision_threshold = decision_threshold

        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")

        # 1. Feature Extractor
        self.extractor = DINOv2Extractor(model_name="facebook/dinov2-base", device=self.device, normalize=True)

        # 2. Memory Bank
        self.faiss_mem = FAISSMemory()
        self._load_memory_bank()

        # 3. Normalising Flow
        self.flow_model: Optional[SimpleNormalizingFlow] = None
        self.pca_model: Any = None
        self.flow_stats: Dict[str, Any] = {}
        self._load_normal_flow()

    def _load_memory_bank(self):
        """Loads FAISS index and metadata."""
        idx_path = os.path.join(self.memory_dir, "normal_index.faiss")
        meta_path = os.path.join(self.memory_dir, "metadata.json")

        if not os.path.exists(idx_path):
            alt_idx = os.path.join(os.path.dirname(self.memory_dir), "..", "models", "bottle", "memory_bank", "bottle_normal.index")
            if os.path.exists(alt_idx):
                idx_path = alt_idx
                meta_path = os.path.join(os.path.dirname(alt_idx), "bottle_metadata.json")

        if os.path.exists(idx_path):
            try:
                self.faiss_mem.load_index(idx_path, metadata_path=meta_path if os.path.exists(meta_path) else None)
            except Exception as e:
                print(f"[NormalityVerifier] Warning: Could not load FAISS index: {e}")
        else:
            feat_path = os.path.join(self.memory_dir, "normal_features.npy")
            if os.path.exists(feat_path):
                feats = np.load(feat_path)
                self.faiss_mem.build_index(feats)

    def _load_normal_flow(self):
        """Loads Normalising Flow model and PCA."""
        flow_path = os.path.join(self.models_dir, "normal_flow.pt")
        pca_path = os.path.join(self.models_dir, "flow_pca.pkl")
        stats_path = os.path.join(self.models_dir, "flow_stats.json")

        if not os.path.exists(flow_path):
            alt_flow = os.path.join(os.path.dirname(self.models_dir), "..", "models", "bottle_dinov2_flow.pt")
            alt_pca = os.path.join(os.path.dirname(self.models_dir), "..", "models", "bottle_dinov2_pca.pkl")
            if os.path.exists(alt_flow):
                flow_path = alt_flow
                pca_path = alt_pca

        if os.path.exists(pca_path):
            try:
                with open(pca_path, "rb") as f:
                    self.pca_model = pickle.load(f)
            except Exception as e:
                print(f"[NormalityVerifier] Warning loading PCA: {e}")

        if os.path.exists(flow_path):
            try:
                flow_data = torch.load(flow_path, map_location=self.device, weights_only=False)
                dim = flow_data.get("dim", 64) if isinstance(flow_data, dict) else 64
                if isinstance(flow_data, dict) and "state_dict" in flow_data and "dim" not in flow_data:
                    sd = flow_data["state_dict"]
                    if "layers.0.net_s.0.weight" in sd and "layers.0.net_s.2.weight" in sd:
                        s_in = sd["layers.0.net_s.0.weight"].shape[1]
                        s_out = sd["layers.0.net_s.2.weight"].shape[0]
                        dim = s_in + s_out
                layers = flow_data.get("num_layers", 4) if isinstance(flow_data, dict) else 4
                self.flow_model = SimpleNormalizingFlow(dim=dim, num_layers=layers).to(self.device)

                if isinstance(flow_data, dict) and "state_dict" in flow_data:
                    self.flow_model.load_state_dict(flow_data["state_dict"], strict=False)
                elif isinstance(flow_data, dict):
                    self.flow_model.load_state_dict(flow_data, strict=False)
                self.flow_model.eval()
            except Exception as e:
                print(f"[NormalityVerifier] Warning loading flow: {e}")

        if os.path.exists(stats_path):
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    self.flow_stats = json.load(f)
            except Exception as e:
                pass

    def verify_candidate_region(
        self,
        image_pil: Image.Image,
        candidate_box: Optional[List[int]],
        grounding_score: float = 0.0,
        grounding_label: str = "",
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Executes Stage 2 verification on candidate defect region.
        """
        w, h = image_pil.size

        # If no candidate region detected
        if candidate_box is None:
            return {
                "detected": False,
                "status": "NO_CANDIDATE_REGION",
                "message": "Normality verification skipped because no candidate defect region was localized by Grounding DINO.",
                "box": None,
                "crop_size": [0, 0],
                "embedding_dim": 768,
                "flow_input_dim": self.pca_model.n_components_ if self.pca_model else 9,
                "memory_similarity": 1.0,
                "memory_deviation": 0.0,
                "nearest_memory_image": "N/A",
                "top_k_similarity": [1.0],
                "mean_top_k_similarity": 1.0,
                "flow_nll": 0.0,
                "flow_log_likelihood": 0.0,
                "flow_anomaly_score": 0.0,
                "contributions": {
                    "grounding": 0.0,
                    "memory_normality": 0.0,
                    "flow_anomaly": 0.0
                },
                "combined_anomaly_score": 0.0,
                "decision_threshold": self.decision_threshold,
                "decision": "NORMAL"
            }

        # 1. Crop candidate region
        x1, y1, x2, y2 = [int(round(c)) for c in candidate_box]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 4, min(w, x2))
        y2 = max(y1 + 4, min(h, y2))
        crop_pil = image_pil.crop((x1, y1, x2, y2))

        # 2. Extract DINOv2 normalized feature (768-D)
        feat_768 = self.extractor.extract_feature_from_crop(crop_pil)
        feat_dim = int(feat_768.shape[0])

        # 3. Memory bank similarity & deviation
        sims, indices, metas = self.faiss_mem.search(feat_768, k=top_k)
        nearest_sim = float(sims[0]) if len(sims) > 0 else 0.85
        nearest_sim = float(np.clip(nearest_sim, 0.0, 1.0))
        memory_deviation = float(np.clip(1.0 - nearest_sim, 0.0, 1.0))
        top_k_sims = [float(s) for s in sims]
        mean_top_k = float(np.mean(top_k_sims)) if top_k_sims else nearest_sim

        nearest_meta = metas[0] if metas and len(metas) > 0 else None
        nearest_img = nearest_meta.get("filename", "normal_sample.png") if isinstance(nearest_meta, dict) else "normal_sample.png"

        # 4. Normalising Flow log likelihood & anomaly deviation
        flow_dim = 9
        if self.flow_model is not None:
            if self.pca_model is not None:
                flow_dim = int(self.pca_model.n_components_)
                feat_pca = self.pca_model.transform(feat_768.reshape(1, -1))
                norm_pca = feat_pca / np.linalg.norm(feat_pca, axis=-1, keepdims=True)
                feat_t = torch.tensor(norm_pca, dtype=torch.float32, device=self.device)
            else:
                feat_t = torch.tensor(feat_768.reshape(1, -1), dtype=torch.float32, device=self.device)

            with torch.no_grad():
                nll_tensor = self.flow_model.compute_nll(feat_t)
                nll = float(nll_tensor.cpu().item())
                log_likelihood = -nll

            # Continuous standard sigmoid normalization without piecewise hard clamping
            mu = self.flow_stats.get("nll_mean", -0.1102)
            tau = 0.80
            flow_anomaly_score = float(1.0 / (1.0 + np.exp(-(nll - mu) / tau)))
            flow_anomaly_score = float(np.clip(flow_anomaly_score, 0.01, 0.99))
        else:
            nll = 0.0
            log_likelihood = 0.0
            flow_anomaly_score = 0.50

        # 5. Mathematically consistent multi-evidence fusion:
        # Normal similarity actively REDUCES anomaly evidence
        # Grounding defect confidence and Flow deviation INCREASE anomaly evidence
        w1, w2, w3 = self.weights  # w1=grounding, w2=memory-normality, w3=flow-anomaly
        loc_evidence = float(np.clip(grounding_score, 0.0, 1.0))

        contrib_grounding = w1 * loc_evidence
        contrib_flow = w3 * flow_anomaly_score
        contrib_memory_normality = w2 * nearest_sim  # Normality reduction term
        base_offset = w2 * 0.75  # Calibration reference anchor

        combined_score = (
            contrib_grounding +
            contrib_flow -
            contrib_memory_normality +
            base_offset
        )
        combined_score = float(np.clip(combined_score, 0.0, 1.0))

        decision = "ANOMALY" if combined_score >= self.decision_threshold else "NORMAL"

        return {
            "detected": True,
            "status": "CANDIDATE_VERIFIED",
            "box": [x1, y1, x2, y2],
            "crop_size": [x2 - x1, y2 - y1],
            "embedding_dim": feat_dim,
            "flow_input_dim": flow_dim,
            "grounding_score": round(loc_evidence, 4),
            "memory_similarity": round(nearest_sim, 4),
            "memory_deviation": round(memory_deviation, 4),
            "nearest_memory_image": nearest_img,
            "top_k_similarity": [round(s, 4) for s in top_k_sims],
            "mean_top_k_similarity": round(mean_top_k, 4),
            "flow_nll": round(nll, 4),
            "flow_log_likelihood": round(log_likelihood, 4),
            "flow_anomaly_score": round(flow_anomaly_score, 4),
            "contributions": {
                "grounding": round(contrib_grounding, 4),
                "memory_normality": round(-contrib_memory_normality, 4),
                "flow_anomaly": round(contrib_flow, 4)
            },
            "combined_anomaly_score": round(combined_score, 4),
            "weights": {"grounding": w1, "memory_normality": w2, "flow": w3},
            "decision_threshold": self.decision_threshold,
            "decision": decision
        }
