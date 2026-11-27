"""
Root wrapper for test_bottle_memory.py
Allows execution directly from repository root.
"""
import os
import sys
import importlib.util

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sub_project = os.path.join(root_dir, "Adaptive_Anomaly_Project")
target_script = os.path.join(sub_project, "scripts", "test_bottle_memory.py")

if sub_project not in sys.path:
    sys.path.insert(0, sub_project)

spec = importlib.util.spec_from_file_location("test_module", target_script)
test_module = importlib.util.module_from_spec(spec)
sys.modules["test_module"] = test_module
spec.loader.exec_module(test_module)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test Normal Bottle Memory Bank")
    parser.add_argument("--config", default="configs/bottle_stage2.yaml", help="Path to config YAML")
    args = parser.parse_args()

    test_module.run_memory_test(args.config)
