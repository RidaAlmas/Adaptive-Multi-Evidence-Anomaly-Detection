"""
Stage 2 Detailed Diagnostic Script (Root Wrapper)
"""
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.join(os.path.dirname(current_dir), "Adaptive_Anomaly_Project")
sys.path.insert(0, project_dir)

from scripts.diagnostic_stage2 import run_diagnostic

if __name__ == "__main__":
    run_diagnostic()
