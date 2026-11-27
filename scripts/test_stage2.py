"""
Workspace root wrapper for test_stage2.py
"""
import os
import sys
import importlib.util

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sub_project = os.path.join(root_dir, "Adaptive_Anomaly_Project")
target_script = os.path.join(sub_project, "scripts", "test_stage2.py")

if sub_project not in sys.path:
    sys.path.insert(0, sub_project)

spec = importlib.util.spec_from_file_location("test_stage2_mod", target_script)
mod = importlib.util.module_from_spec(spec)
sys.modules["test_stage2_mod"] = mod
spec.loader.exec_module(mod)

run_stage2_test = mod.run_stage2_test

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Stage 2 Multi-Modal Normality Verification Test")
    parser.add_argument("--samples-dir", default=None, help="Directory containing test samples")
    parser.add_argument("--output-dir", default=None, help="Output directory for visualizations")
    parser.add_argument("--threshold", type=float, default=0.355, help="Decision threshold")
    args = parser.parse_args()

    run_stage2_test(
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        decision_threshold=args.threshold
    )
