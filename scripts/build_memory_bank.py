"""
Workspace root wrapper for build_memory_bank.py
"""
import os
import sys
import importlib.util

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sub_project = os.path.join(root_dir, "Adaptive_Anomaly_Project")
target_script = os.path.join(sub_project, "scripts", "build_memory_bank.py")

if sub_project not in sys.path:
    sys.path.insert(0, sub_project)

spec = importlib.util.spec_from_file_location("build_memory_bank_mod", target_script)
mod = importlib.util.module_from_spec(spec)
sys.modules["build_memory_bank_mod"] = mod
spec.loader.exec_module(mod)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build Normal Product Memory Bank")
    parser.add_argument("--data-dir", default=None, help="Directory containing normal images")
    parser.add_argument("--output-dir", default=None, help="Output directory for memory bank")
    parser.add_argument("--model", default="facebook/dinov2-base", help="DINOv2 model name")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    mod.build_memory_bank(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        device=args.device
    )
