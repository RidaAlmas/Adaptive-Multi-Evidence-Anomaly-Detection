"""
Stage 2: Train Normalising Flow on Normal DINOv2 Features
Trains an affine coupling Normalising Flow (RealNVP architecture)
exclusively on confirmed normal bottle visual embeddings.
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir) if os.path.basename(current_dir) == "scripts" else current_dir
backend_dir = os.path.join(project_dir, "backend")

for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# pyrefly: ignore [missing-import]
from models.loader import SimpleNormalizingFlow


def train_normal_flow(
    features_path: str = None,
    output_dir: str = None,
    pca_dim: int = 64,
    epochs: int = 35,
    lr: float = 1e-3,
    device: str = "auto"
):
    if features_path is None:
        features_path = os.path.join(project_dir, "data", "memory_bank", "normal_features.npy")
        if not os.path.exists(features_path):
            alt_path = os.path.join(project_dir, "models", "bottle", "memory_bank", "bottle_normal_features.npy")
            if os.path.exists(alt_path):
                features_path = alt_path

    if output_dir is None:
        output_dir = os.path.join(project_dir, "data", "models")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load normal features
    if not os.path.exists(features_path):
        from scripts.build_memory_bank import build_memory_bank
        print(f"Features file {features_path} not found. Running build_memory_bank first...")
        build_memory_bank()

    raw_features = np.load(features_path).astype(np.float32)
    n_samples, orig_dim = raw_features.shape

    # 2. Dimensionality reduction (PCA: 768 -> min(n_samples - 1, pca_dim))
    actual_pca_dim = min(pca_dim, n_samples - 1) if n_samples > 1 else 1
    actual_pca_dim = max(actual_pca_dim, 2)
    actual_pca_dim = min(actual_pca_dim, 64)

    pca = PCA(n_components=actual_pca_dim, random_state=42)
    reduced_features = pca.fit_transform(raw_features)

    # L2-normalize reduced features
    norm_reduced = reduced_features / np.linalg.norm(reduced_features, axis=-1, keepdims=True)

    # 3. Model setup
    dev = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
    flow_model = SimpleNormalizingFlow(dim=actual_pca_dim, num_layers=4).to(dev)
    optimizer = torch.optim.Adam(flow_model.parameters(), lr=lr, weight_decay=1e-5)

    dataset_tensor = torch.tensor(norm_reduced, dtype=torch.float32)
    batch_size = max(2, min(16, n_samples))
    loader = torch.utils.data.DataLoader(dataset_tensor, batch_size=batch_size, shuffle=True)

    # 4. Training loop
    flow_model.train()
    final_loss = 0.0

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(dev)
            optimizer.zero_grad()
            nll = flow_model.compute_nll(batch)
            loss = torch.mean(nll)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        final_loss = total_loss / len(loader)

    # 5. Compute learned calibration statistics for normalization
    flow_model.eval()
    with torch.no_grad():
        all_t = dataset_tensor.to(dev)
        normal_nll = flow_model.compute_nll(all_t).cpu().numpy()

    stats = {
        "nll_mean": float(np.mean(normal_nll)),
        "nll_std": float(np.std(normal_nll)),
        "nll_p95": float(np.percentile(normal_nll, 95)),
        "nll_min": float(np.min(normal_nll)),
        "nll_max": float(np.max(normal_nll)),
        "pca_dim": actual_pca_dim,
        "orig_dim": orig_dim,
        "n_samples": n_samples
    }

    # 6. Save model and metadata
    model_save_path = os.path.join(output_dir, "normal_flow.pt")
    pca_save_path = os.path.join(output_dir, "flow_pca.pkl")
    stats_save_path = os.path.join(output_dir, "flow_stats.json")

    torch.save({
        "state_dict": flow_model.state_dict(),
        "dim": actual_pca_dim,
        "num_layers": 4
    }, model_save_path)

    with open(pca_save_path, "wb") as f:
        pickle.dump(pca, f)

    with open(stats_save_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Mirror for legacy backend/models
    backend_models = os.path.join(project_dir, "models")
    if os.path.exists(backend_models):
        torch.save({"state_dict": flow_model.state_dict()}, os.path.join(backend_models, "bottle_dinov2_flow.pt"))
        with open(os.path.join(backend_models, "bottle_dinov2_pca.pkl"), "wb") as f:
            pickle.dump(pca, f)

    rel_model = os.path.relpath(model_save_path, project_dir).replace("\\", "/")

    # Print requested output
    print("NORMAL FLOW TRAINING")
    print("--------------------")
    print(f"Samples: {n_samples}")
    print(f"Input dimension: {actual_pca_dim}")
    print(f"Epochs: {epochs}")
    print(f"Final loss: {final_loss:.4f}")
    print(f"Model saved: {rel_model}")

    return {
        "model_path": model_save_path,
        "pca_path": pca_save_path,
        "stats_path": stats_save_path,
        "final_loss": final_loss
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Normalising Flow on Normal DINOv2 Embeddings")
    parser.add_argument("--features", default=None, help="Path to normal_features.npy")
    parser.add_argument("--output-dir", default=None, help="Directory to save normal_flow.pt")
    parser.add_argument("--pca-dim", type=int, default=64, help="PCA reduced dimension")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    train_normal_flow(
        features_path=args.features,
        output_dir=args.output_dir,
        pca_dim=args.pca_dim,
        epochs=args.epochs,
        device=args.device
    )
