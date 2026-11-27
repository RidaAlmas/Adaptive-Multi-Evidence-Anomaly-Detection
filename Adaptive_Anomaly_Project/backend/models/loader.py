import os
import pickle
import time
import json
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional

# Simple Normalizing Flow Coupling Block for Feature Density Estimation
class CouplingLayer(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 128):
        super().__init__()
        self.dim = dim
        self.split_dim = dim // 2
        self.net_s = nn.Sequential(
            nn.Linear(self.split_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, dim - self.split_dim),
            nn.Tanh()
        )
        self.net_t = nn.Sequential(
            nn.Linear(self.split_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, dim - self.split_dim)
        )

    def forward(self, x: torch.Tensor):
        x1 = x[:, :self.split_dim]
        x2 = x[:, self.split_dim:]
        s = self.net_s(x1)
        t = self.net_t(x1)
        z2 = x2 * torch.exp(s) + t
        log_det = torch.sum(s, dim=-1)
        return torch.cat([x1, z2], dim=-1), log_det

    def inverse(self, z: torch.Tensor):
        z1 = z[:, :self.split_dim]
        z2 = z[:, self.split_dim:]
        s = self.net_s(z1)
        t = self.net_t(z1)
        x2 = (z2 - t) * torch.exp(-s)
        return torch.cat([z1, x2], dim=-1)

class SimpleNormalizingFlow(nn.Module):
    def __init__(self, dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList([CouplingLayer(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor):
        log_det_sum = 0
        z = x
        for i, layer in enumerate(self.layers):
            z, log_det = layer(z)
            log_det_sum = log_det_sum + log_det
            # Permute dimensions across alternating layers
            if i % 2 == 0:
                z = torch.flip(z, dims=[-1])
        return z, log_det_sum

    def compute_nll(self, x: torch.Tensor) -> torch.Tensor:
        """Computes negative log-likelihood under standard Gaussian prior."""
        z, log_det = self.forward(x)
        # Prior log prob: -0.5 * (z^2 + log(2*pi))
        prior_ll = -0.5 * torch.sum(z ** 2 + np.log(2 * np.pi), dim=-1)
        total_ll = prior_ll + log_det
        return -total_ll  # NLL

class ModelRegistry:
    """
    Central repository for trained memory bank, normalizing flow, PCA,
    and calibration statistics for Stage 1 DINOv2 pipeline.
    """
    def __init__(self, models_dir: Optional[str] = None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(os.path.dirname(base_dir), "models")
            if os.path.exists(candidate):
                models_dir = candidate
            else:
                models_dir = os.path.join(base_dir, "..", "models")
        
        self.models_dir = os.path.abspath(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.memory_bank: Optional[torch.Tensor] = None
        self.memory_bank_adaptive: Optional[torch.Tensor] = None
        self.flow_model: Optional[SimpleNormalizingFlow] = None
        self.pca_model: Any = None
        self.calibration_stats: Dict[str, float] = {}
        self.calibrated_threshold: float = 0.60
        
        self.feature_model: str = "DINOv2-base"
        self.feature_dimension: int = 768
        self.pca_dimension: int = 64
        
        # Adaptive tracking state
        self.adaptive_history = []
        self.online_updates = 0
        self.base_prototype_count = 400
        self.adaptive_prototype_count = 400
        self.drift_index = 0.042
        
        self.status = {
            "device": str(self.device),
            "models_dir": self.models_dir,
            "feature_model": self.feature_model,
            "feature_dimension": self.feature_dimension,
            "pca_dimension": self.pca_dimension,
            "memory_loaded": False,
            "memory_adaptive_loaded": False,
            "flow_loaded": False,
            "pca_loaded": False,
            "mode": "dinov2_stage1_calibrated"
        }
        
        self.load_models()

    def load_models(self):
        """Loads DINOv2 artifacts if available, with baseline fallback."""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir, exist_ok=True)

        # Primary DINOv2 model paths
        mem_path = os.path.join(self.models_dir, "bottle_dinov2_memory.pt")
        mem_adapt_path = os.path.join(self.models_dir, "bottle_dinov2_memory_adaptive.pt")
        flow_path = os.path.join(self.models_dir, "bottle_dinov2_flow.pt")
        pca_path = os.path.join(self.models_dir, "bottle_dinov2_pca.pkl")
        calib_path = os.path.join(self.models_dir, "bottle_dinov2_calibration.pkl")
        thresh_path = os.path.join(self.models_dir, "bottle_threshold.json")

        # Fallback to old ResNet baseline if DINOv2 files not yet generated
        if not os.path.exists(mem_path):
            mem_path = os.path.join(self.models_dir, "bottle_memory.pt")
        if not os.path.exists(mem_adapt_path):
            mem_adapt_path = os.path.join(self.models_dir, "bottle_memory_adaptive.pt")
        if not os.path.exists(flow_path):
            flow_path = os.path.join(self.models_dir, "bottle_flow.pt")
        if not os.path.exists(pca_path):
            pca_path = os.path.join(self.models_dir, "bottle_pca.pkl")

        # 1. Base Memory Bank
        if os.path.exists(mem_path):
            try:
                data = torch.load(mem_path, map_location=self.device, weights_only=False)
                if isinstance(data, dict) and "memory" in data:
                    self.memory_bank = data["memory"].to(self.device)
                elif isinstance(data, torch.Tensor):
                    self.memory_bank = data.to(self.device)
                self.status["memory_loaded"] = True
                self.base_prototype_count = self.memory_bank.shape[0]
                self.adaptive_prototype_count = self.base_prototype_count
            except Exception as e:
                print(f"[ModelRegistry] Error loading memory bank: {e}")

        # 2. Adaptive Memory Bank
        if os.path.exists(mem_adapt_path):
            try:
                data = torch.load(mem_adapt_path, map_location=self.device, weights_only=False)
                if isinstance(data, dict) and "memory" in data:
                    self.memory_bank_adaptive = data["memory"].to(self.device)
                elif isinstance(data, torch.Tensor):
                    self.memory_bank_adaptive = data.to(self.device)
                self.status["memory_adaptive_loaded"] = True
                self.adaptive_prototype_count = self.memory_bank_adaptive.shape[0]
            except Exception as e:
                print(f"[ModelRegistry] Error loading adaptive memory: {e}")
        elif self.memory_bank is not None:
            self.memory_bank_adaptive = self.memory_bank.clone()
            self.status["memory_adaptive_loaded"] = True

        # 3. Normalizing Flow Model
        if os.path.exists(flow_path):
            try:
                flow_data = torch.load(flow_path, map_location=self.device, weights_only=False)
                dim = 64
                if isinstance(flow_data, dict) and "dim" in flow_data:
                    dim = flow_data["dim"]
                elif isinstance(flow_data, dict) and "state_dict" in flow_data:
                    sd = flow_data["state_dict"]
                    if "layers.0.net_s.0.weight" in sd and "layers.0.net_s.2.weight" in sd:
                        s_in = sd["layers.0.net_s.0.weight"].shape[1]
                        s_out = sd["layers.0.net_s.2.weight"].shape[0]
                        dim = s_in + s_out
                self.flow_model = SimpleNormalizingFlow(dim=dim).to(self.device)
                if isinstance(flow_data, dict) and "state_dict" in flow_data:
                    self.flow_model.load_state_dict(flow_data["state_dict"], strict=False)
                elif isinstance(flow_data, nn.Module):
                    self.flow_model = flow_data.to(self.device)
                elif isinstance(flow_data, dict):
                    self.flow_model.load_state_dict(flow_data, strict=False)
                self.flow_model.eval()
                self.pca_dimension = dim
                self.status["pca_dimension"] = dim
                self.status["flow_loaded"] = True
            except Exception as e:
                print(f"[ModelRegistry] Error loading flow model: {e}")

        # 4. PCA Projection
        if os.path.exists(pca_path):
            try:
                with open(pca_path, "rb") as f:
                    self.pca_model = pickle.load(f)
                self.status["pca_loaded"] = True
            except Exception as e:
                print(f"[ModelRegistry] Error loading PCA: {e}")

        # 5. Calibration Statistics
        if os.path.exists(calib_path):
            try:
                with open(calib_path, "rb") as f:
                    self.calibration_stats = pickle.load(f)
            except Exception as e:
                print(f"[ModelRegistry] Error loading calibration stats: {e}")

        # 6. Calibrated Threshold
        if os.path.exists(thresh_path):
            try:
                with open(thresh_path, "r") as f:
                    tdata = json.load(f)
                    self.calibrated_threshold = float(tdata.get("calibrated_threshold", 0.60))
            except Exception as e:
                print(f"[ModelRegistry] Error loading threshold: {e}")

        if all([self.status["memory_loaded"], self.status["flow_loaded"], self.status["pca_loaded"]]):
            self.status["mode"] = "dinov2_stage1_calibrated"
        else:
            self.status["mode"] = "standalone_calibrated"

    def get_status(self) -> Dict[str, Any]:
        return {
            **self.status,
            "feature_model": self.feature_model,
            "feature_dimension": self.feature_dimension,
            "base_prototype_count": self.base_prototype_count,
            "adaptive_prototype_count": self.adaptive_prototype_count,
            "drift_index": self.drift_index,
            "online_updates": self.online_updates,
            "calibrated_threshold": self.calibrated_threshold,
            "target_product": "Bottle (MVTec AD)"
        }

    def record_adaptation_step(self, drift_delta: float = 0.003, prototypes_added: int = 15):
        """Simulates or commits an online adaptive memory update."""
        self.online_updates += 1
        self.drift_index = round(min(0.20, self.drift_index + drift_delta), 4)
        self.adaptive_prototype_count += prototypes_added
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "update_id": self.online_updates,
            "drift_index": self.drift_index,
            "prototypes_total": self.adaptive_prototype_count,
            "status": "Nominal Adaptation" if self.drift_index < 0.15 else "Review Threshold"
        }
        self.adaptive_history.append(entry)
        return entry
