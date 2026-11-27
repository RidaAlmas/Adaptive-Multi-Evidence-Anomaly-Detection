"""
Workspace root wrapper for train_normal_flow.py
"""
import os
import sys
import importlib.util

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sub_project = os.path.join(root_dir, "Adaptive_Anomaly_Project")
target_script = os.path.join(sub_project, "scripts", "train_normal_flow.py")

if sub_project not in sys.path:
    sys.path.insert(0, sub_project)

spec = importlib.util.spec_from_file_location("train_normal_flow_mod", target_script)
mod = importlib.util.module_from_spec(spec)
sys.modules["train_normal_flow_mod"] = mod
spec.loader.exec_module(mod)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Normalising Flow on Normal DINOv2 Embeddings")
    parser.add_argument("--features", default=None, help="Path to normal_features.npy")
    parser.add_argument("--output-dir", default=None, help="Directory to save normal_flow.pt")
    parser.add_argument("--pca-dim", type=int, default=64, help="PCA reduced dimension")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    mod.train_normal_flow(
        features_path=args.features,
        output_dir=args.output_dir,
        pca_dim=args.pca_dim,
        epochs=args.epochs,
        device=args.device
    )
