"""
PHASE 1 - FORENSIC IMPORT ISOLATION
Each import is timed in strict isolation.
This script does NOT import the full inference_engine.py
"""
import sys
import time
import os

LOG_FILE = "DEBUG_TRACE.md"

with open(LOG_FILE, "w") as f:
    f.write("# DEBUG TRACE — Forensic Hang Analysis\n\n")
    f.write("## Phase 1: Import Isolation\n\n")
    f.write("Every import is tested independently with precise timing.\n\n")
    f.write("| Step | Import | Time (s) | Status |\n")
    f.write("|------|--------|----------|--------|\n")
    f.flush()

def log(step, name, elapsed, status):
    with open(LOG_FILE, "a") as f:
        f.write(f"| {step} | {name} | {elapsed:.4f} | {status} |\n")
        f.flush()
    print(f"STEP {step}: {name} — {elapsed:.4f}s — {status}")
    sys.stdout.flush()

# --- STEP 1: os ---
step = 1
t = time.time()
# already imported
elapsed = time.time() - t
log(step, "`os`", elapsed, "PASS (pre-imported)")

# --- STEP 2: time ---
step = 2
t = time.time()
# already imported
elapsed = time.time() - t
log(step, "`time`", elapsed, "PASS (pre-imported)")

# --- STEP 3: sys ---
step = 3
t = time.time()
# already imported
elapsed = time.time() - t
log(step, "`sys`", elapsed, "PASS (pre-imported)")

# --- STEP 4: torch ---
step = 4
print(f"STEP {step}: Importing torch...")
sys.stdout.flush()
t = time.time()
import torch
elapsed = time.time() - t
log(step, "`torch`", elapsed, "PASS")

# --- STEP 5: numpy ---
step = 5
print(f"STEP {step}: Importing numpy...")
sys.stdout.flush()
t = time.time()
import numpy as np
elapsed = time.time() - t
log(step, "`numpy`", elapsed, "PASS")

# --- STEP 6: PIL ---
step = 6
print(f"STEP {step}: Importing PIL.Image...")
sys.stdout.flush()
t = time.time()
from PIL import Image
elapsed = time.time() - t
log(step, "`PIL.Image`", elapsed, "PASS")

# --- STEP 7: cv2 ---
step = 7
print(f"STEP {step}: Importing cv2...")
sys.stdout.flush()
t = time.time()
import cv2
elapsed = time.time() - t
log(step, "`cv2`", elapsed, "PASS")

# --- STEP 8: sahi AutoDetectionModel ---
step = 8
print(f"STEP {step}: Importing sahi.AutoDetectionModel...")
sys.stdout.flush()
t = time.time()
from sahi import AutoDetectionModel
elapsed = time.time() - t
log(step, "`sahi.AutoDetectionModel`", elapsed, "PASS")

# --- STEP 9: sahi.predict ---
step = 9
print(f"STEP {step}: Importing sahi.predict...")
sys.stdout.flush()
t = time.time()
from sahi.predict import get_sliced_prediction, get_prediction
elapsed = time.time() - t
log(step, "`sahi.predict`", elapsed, "PASS")

# --- STEP 10: sahi.prediction ---
step = 10
print(f"STEP {step}: Importing sahi.prediction.ObjectPrediction...")
sys.stdout.flush()
t = time.time()
from sahi.prediction import ObjectPrediction
elapsed = time.time() - t
log(step, "`sahi.prediction.ObjectPrediction`", elapsed, "PASS")

# --- STEP 11: ensemble_boxes ---
step = 11
print(f"STEP {step}: Importing ensemble_boxes...")
sys.stdout.flush()
t = time.time()
from ensemble_boxes import nms, soft_nms, weighted_boxes_fusion
elapsed = time.time() - t
log(step, "`ensemble_boxes`", elapsed, "PASS")

# --- STEP 12: mmdet.apis ---
step = 12
print(f"STEP {step}: Importing mmdet.apis (init_detector, inference_detector)...")
sys.stdout.flush()
t = time.time()
from mmdet.apis import init_detector, inference_detector
elapsed = time.time() - t
log(step, "`mmdet.apis` (`init_detector`, `inference_detector`)", elapsed, "PASS")

print("\n--- ALL IMPORTS PASSED ---")
print("Phase 1 complete. Check DEBUG_TRACE.md.")
sys.stdout.flush()

with open(LOG_FILE, "a") as f:
    f.write("\n\n## Phase 1 Verdict\n")
    f.write("All imports completed successfully. Hang does NOT occur at import level.\n")
    f.flush()
