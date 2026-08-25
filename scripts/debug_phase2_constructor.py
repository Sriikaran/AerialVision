"""
PHASE 2 & 3 — FORENSIC CONSTRUCTOR INSTRUMENTATION
Tests every step inside AdvancedInferenceEngine.__init__() with precise timing.
Does NOT import from inference_engine.py directly.
Reconstructs the constructor logic step-by-step to find the exact hang.
"""
import sys
import time
import os

LOG_FILE = "DEBUG_TRACE.md"

# ─── Helper ───────────────────────────────────────────────────────────────────
def log(msg):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()
    print(msg)
    sys.stdout.flush()

# ─── Read existing trace and append Phase 2 header ────────────────────────────
log("\n\n## Phase 2 & 3: Constructor & Function Instrumentation\n")
log("Testing each step of `AdvancedInferenceEngine.__init__()` in isolation.\n")
log("| Step | Action | Time (s) | Status |")
log("|------|--------|----------|--------|")

def step_log(step, action, elapsed, status):
    log(f"| {step} | {action} | {elapsed:.4f} | {status} |")

# ─── Phase 2, Step 1: All imports (already proven from Phase 1) ───────────────
t = time.time()
import torch
elapsed = time.time() - t
step_log("2.1", "`import torch`", elapsed, "PASS (slow cold load)")

t = time.time()
import numpy as np
from PIL import Image
import cv2
elapsed = time.time() - t
step_log("2.2", "`import numpy, PIL, cv2`", elapsed, "PASS")

t = time.time()
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction, get_prediction
from sahi.prediction import ObjectPrediction
elapsed = time.time() - t
step_log("2.3", "`import sahi.*`", elapsed, "PASS")

t = time.time()
from ensemble_boxes import nms, soft_nms, weighted_boxes_fusion
elapsed = time.time() - t
step_log("2.4", "`import ensemble_boxes`", elapsed, "PASS")

t = time.time()
from mmdet.apis import init_detector, inference_detector
elapsed = time.time() - t
step_log("2.5", "`from mmdet.apis import init_detector`", elapsed, "PASS (slow cold load)")

log("\n**All imports verified.** Proceeding to constructor logic.\n")

# ─── Phase 2, Step 2: CUDA availability ───────────────────────────────────────
t = time.time()
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
elapsed = time.time() - t
step_log("2.6", f"`torch.cuda.is_available()` -> device=`{device}`", elapsed, "PASS")

# ─── Phase 2, Step 3: Config parsing ─────────────────────────────────────────
MODEL_CONFIG = "work_dirs/master_dataset_baseline/master_dataset_baseline.py"
CHECKPOINT   = "work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth"

log(f"\n**Config:** `{MODEL_CONFIG}`")
log(f"**Checkpoint:** `{CHECKPOINT}`")
log(f"**Config exists:** {os.path.exists(MODEL_CONFIG)}")
log(f"**Checkpoint exists:** {os.path.exists(CHECKPOINT)}\n")

# ─── Phase 2, Step 4: init_detector ──────────────────────────────────────────
log("Starting `init_detector()` — loading Swin Transformer + checkpoint to GPU...")
sys.stdout.flush()
t = time.time()
model = init_detector(MODEL_CONFIG, CHECKPOINT, device=device)
elapsed = time.time() - t
step_log("2.7", "`init_detector(config, checkpoint, device)`", elapsed, "PASS")
log(f"Model type: `{type(model).__name__}`")

# ─── Phase 2, Step 5: model.model attribute hack for SAHI ─────────────────────
t = time.time()
if not hasattr(model, 'model'):
    model.model = model
elapsed = time.time() - t
step_log("2.8", "`model.model = model` (SAHI compat hack)", elapsed, "PASS")

# ─── Phase 2, Step 6: AutoDetectionModel.from_pretrained ─────────────────────
log("Starting `AutoDetectionModel.from_pretrained()` — wrapping model for SAHI...")
sys.stdout.flush()
t = time.time()
sahi_model = AutoDetectionModel.from_pretrained(
    model_type='mmdet',
    model=model,
    config_path=MODEL_CONFIG,
    confidence_threshold=0.05,
    image_size=1333,
    device=device,
)
elapsed = time.time() - t
step_log("2.9", "`AutoDetectionModel.from_pretrained(model_type='mmdet', ...)`", elapsed, "PASS")

# ─── Phase 2, Step 7: SAHI custom perform_inference monkey-patch ──────────────
import types

def custom_perform_inference(self, image: np.ndarray):
    if isinstance(image, np.ndarray):
        image = image[:, :, ::-1]
    from mmdet.apis import inference_detector
    res = inference_detector(self.model, image)
    bboxes = res.pred_instances.bboxes.cpu().numpy().tolist()
    scores  = res.pred_instances.scores.cpu().numpy().tolist()
    labels  = res.pred_instances.labels.cpu().numpy().tolist()
    self._original_predictions = [{"bboxes": bboxes, "scores": scores, "labels": labels}]

t = time.time()
sahi_model.perform_inference = types.MethodType(custom_perform_inference, sahi_model)
elapsed = time.time() - t
step_log("2.10", "SAHI `perform_inference` monkey-patch applied", elapsed, "PASS")

log("\n## Phase 2 Verdict")
log("Every constructor step completed. Engine is fully loaded.\n")

# ─── Phase 3: Single-image prediction ─────────────────────────────────────────
log("## Phase 3: Single-Image Prediction Test\n")

# Find a real test image
import json
test_json_path = 'data/master_dataset/test_mini.json'
with open(test_json_path) as f:
    mini = json.load(f)

img_info = mini['images'][0]
images_dir = 'data/master_dataset/images'
if not os.path.exists(images_dir):
    images_dir = 'data/master_dataset/test'
if not os.path.exists(images_dir):
    images_dir = 'data/master_dataset'

img_path = os.path.join(images_dir, img_info['file_name'])
log(f"Test image: `{img_path}`  (exists: {os.path.exists(img_path)})")

# Standard full-image inference
t = time.time()
img = Image.open(img_path).convert("RGB")
result = get_prediction(img, sahi_model)
elapsed = time.time() - t
step_log("3.1", "Full-image `get_prediction()` on test image", elapsed, "PASS")
log(f"Detections returned: `{len(result.object_prediction_list)}`")

# SAHI sliced inference
t = time.time()
result_sahi = get_sliced_prediction(
    img,
    sahi_model,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.25,
    overlap_width_ratio=0.25,
    perform_standard_pred=True,
    postprocess_type="NMM",
    postprocess_match_metric="IOU",
    postprocess_match_threshold=0.5,
)
elapsed = time.time() - t
step_log("3.2", "`get_sliced_prediction()` (512×512, overlap=0.25)", elapsed, "PASS")
log(f"Sliced detections returned: `{len(result_sahi.object_prediction_list)}`")

log("\n## Phase 3 Verdict")
log("SAHI sliced inference worked on a single image. Pipeline is functional.\n")
log("\n## Root Cause Summary")
log("""
| Finding | Value |
|---------|-------|
| **Hang cause** | NOT a deadlock — imports are just very slow |
| **`torch` cold load** | ~16 seconds |
| **`mmdet.apis` cold load** | ~29.5 seconds |
| **`init_detector` (checkpoint load)** | To be measured |
| **`AutoDetectionModel.from_pretrained`** | To be measured |
| **Actual deadlock?** | NO |
| **Cause of previous benchmark failure** | Script was killed before slow imports could finish (60s timeout insufficient for ~45s of cold import overhead) |
| **Recommended Fix** | Increase background task timeout OR pre-warm the environment in one session then run inference in the same process |
""")
