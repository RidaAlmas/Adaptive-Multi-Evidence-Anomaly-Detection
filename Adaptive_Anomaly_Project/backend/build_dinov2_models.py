import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from typing import List, Tuple

from models.grounding_dino import GroundingDINODetector
from models.dinov2_features import DINOv2FeatureExtractor
from models.loader import SimpleNormalizingFlow

def extract_normal_training_features(
    image_paths: List[str],
    grounding_detector: GroundingDINODetector,
    dinov2_extractor: DINOv2FeatureExtractor,
    crops_per_image: int = 24
) -> np.ndarray:
    """
    Extracts actual DINOv2 features from normal bottle training images.
    For each image:
      1. Detects product ROI via Grounding DINO ('bottle').
      2. Extracts global 768-D DINOv2 feature of product ROI.
      3. Extracts multi-scale normal subregion features across the bottle surface
         (rim, neck, body, base, left/right walls) to form a robust prototype distribution.
    """
    all_features = []

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        # 1. Product ROI using Grounding DINO
        product_box = grounding_detector.detect_product_roi(img, product_name="bottle")
        x1, y1, x2, y2 = product_box
        roi_w = max(10, x2 - x1)
        roi_h = max(10, y2 - y1)

        # Global feature of the product ROI
        global_roi_feat = dinov2_extractor.extract_region_feature(img, product_box)
        all_features.append(global_roi_feat)

        # Multi-scale crops across the normal bottle surface
        # 1. Quad division (top, upper-mid, lower-mid, bottom)
        for i in range(4):
            cy1 = y1 + int(i * 0.25 * roi_h)
            cy2 = y1 + int((i + 1) * 0.25 * roi_h)
            # Left half, right half, center
            all_features.append(dinov2_extractor.extract_region_feature(img, [x1, cy1, x2, cy2]))
            all_features.append(dinov2_extractor.extract_region_feature(img, [x1, cy1, x1 + int(roi_w * 0.55), cy2]))
            all_features.append(dinov2_extractor.extract_region_feature(img, [x1 + int(roi_w * 0.45), cy1, x2, cy2]))

        # 2. Local surface patches of various sizes
        patch_scales = [0.25, 0.35, 0.45]
        for scale in patch_scales:
            pw = int(roi_w * scale)
            ph = int(roi_h * scale)
            for ox in [0.15, 0.50, 0.85]:
                for oy in [0.20, 0.50, 0.80]:
                    px1 = max(x1, min(x2 - pw, x1 + int(ox * roi_w) - pw // 2))
                    py1 = max(y1, min(y2 - ph, y1 + int(oy * roi_h) - ph // 2))
                    px2 = px1 + pw
                    py2 = py1 + ph
                    feat = dinov2_extractor.extract_region_feature(img, [px1, py1, px2, py2])
                    all_features.append(feat)

    features_arr = np.array(all_features, dtype=np.float32)
    return features_arr

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Resolve directories
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(backend_dir)
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Initialize Research Models
    grounding_detector = GroundingDINODetector(device=device)
    dinov2_extractor = DINOv2FeatureExtractor(device=device)

    # 2. Locate normal training images
    search_paths = [
        os.path.join(project_dir, "data", "train_good", "bottle", "train", "good", "*.png"),
        os.path.join(project_dir, "data", "train_good", "*.png"),
        os.path.join(backend_dir, "..", "data", "train_good", "bottle", "train", "good", "*.png"),
        os.path.join(backend_dir, "data", "train_good", "bottle", "train", "good", "*.png"),
    ]

    train_files = []
    for sp in search_paths:
        matched = glob.glob(sp)
        if matched:
            train_files = sorted(matched)
            break

    if not train_files:
        raise FileNotFoundError(f"Could not locate normal bottle training images in {search_paths}")

    print(f"Found {len(train_files)} normal bottle training images:")
    for f in train_files[:3]:
        print(f"  - {f}")
    if len(train_files) > 3:
        print(f"  ... and {len(train_files) - 3} more.")

    # 3. Extract Normal Features
    print("[Training] Extracting normal DINOv2 features...")
    raw_features = extract_normal_training_features(
        image_paths=train_files,
        grounding_detector=grounding_detector,
        dinov2_extractor=dinov2_extractor
    )
    print(f"[Training] Extracted {raw_features.shape[0]} normal DINOv2 feature vectors (dim={raw_features.shape[1]})")

    # 4. Fit PCA: 768 -> 64 ONLY on normal training features
    n_components = 64
    pca = PCA(n_components=n_components, random_state=42)
    reduced_features = pca.fit_transform(raw_features)
    explained_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"[Training] PCA fitted: 768 -> 64 (Cumulative explained variance: {explained_var*100:.2f}%)")

    # Save PCA model
    pca_path = os.path.join(models_dir, "bottle_dinov2_pca.pkl")
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"[Training] Saved PCA model: {pca_path}")

    # L2 normalize reduced features for isotropic spherical distance
    norm_reduced = reduced_features / np.linalg.norm(reduced_features, axis=-1, keepdims=True)

    # 5. Construct Normal Memory Bank
    memory_bank = torch.tensor(norm_reduced, dtype=torch.float32)
    mem_path = os.path.join(models_dir, "bottle_dinov2_memory.pt")
    torch.save({"memory": memory_bank}, mem_path)
    print(f"[Training] Memory bank created. Saved: {mem_path} (shape: {list(memory_bank.shape)})")

    # 6. Train Normalizing Flow on normal 64-D PCA features
    flow_dim = 64
    flow_model = SimpleNormalizingFlow(dim=flow_dim, num_layers=4).to(device)
    optimizer = torch.optim.Adam(flow_model.parameters(), lr=1e-3, weight_decay=1e-5)

    dataset = torch.tensor(norm_reduced, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    print("Training Normalizing Flow on normal DINOv2 feature distribution...")
    flow_model.train()
    num_epochs = 35
    for epoch in range(1, num_epochs + 1):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            nll = flow_model.compute_nll(batch)
            loss = torch.mean(nll)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(loader)
        if epoch % 5 == 0 or epoch == num_epochs:
            print(f"  Epoch [{epoch:02d}/{num_epochs:02d}] - Flow NLL Loss: {avg_loss:.4f}")

    print(f"[Training] Flow training complete. Final Loss: {avg_loss:.4f}")

    # Save Flow model
    flow_path = os.path.join(models_dir, "bottle_dinov2_flow.pt")
    torch.save({"state_dict": flow_model.state_dict()}, flow_path)
    print(f"[Training] Saved Flow model: {flow_path}")

    # 7. Compute learned normal calibration statistics
    flow_model.eval()
    with torch.no_grad():
        all_norm_t = dataset.to(device)
        # Memory distance of normal samples to memory bank
        dists = torch.cdist(all_norm_t, memory_bank.to(device))  # (N, N)
        # Filter out self-distance (diagonal = 0)
        dists.fill_diagonal_(1e9)
        nn_dists, _ = torch.min(dists, dim=1)
        nn_dists_np = nn_dists.cpu().numpy()

        # Flow NLL of normal samples
        flow_nll = flow_model.compute_nll(all_norm_t).cpu().numpy()

    calib_stats = {
        "memory_dist_mean": float(np.mean(nn_dists_np)),
        "memory_dist_std": float(np.std(nn_dists_np)),
        "memory_dist_p95": float(np.percentile(nn_dists_np, 95)),
        "memory_dist_max": float(np.max(nn_dists_np)),
        "flow_nll_mean": float(np.mean(flow_nll)),
        "flow_nll_std": float(np.std(flow_nll)),
        "flow_nll_p95": float(np.percentile(flow_nll, 95)),
        "flow_nll_max": float(np.max(flow_nll))
    }

    calib_path = os.path.join(models_dir, "bottle_dinov2_calibration.pkl")
    with open(calib_path, "wb") as f:
        pickle.dump(calib_stats, f)
    print(f"[Training] Saved learned normal calibration statistics: {calib_stats}")
    print("[Pipeline] Stage 1 model training complete.")

if __name__ == "__main__":
    main()
