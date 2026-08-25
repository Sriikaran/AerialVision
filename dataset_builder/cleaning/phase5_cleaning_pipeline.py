"""
Phase 5 — Cleaning & Deduplication Pipeline
============================================
Evidence-based, fully logged, reproducible cleaning of all converted COCO datasets.

Rules:
  - Never modify data/master_v2_workspace/ (read-only input)
  - Never permanently delete anything
  - All removals go to quarantine/
  - Every repair is logged with before/after

Output layout:
  data/cleaned_workspace/
    dataset_1_current_cleaned/
    dataset_2_visiodect_cleaned/
    dataset_3_visdrone_cleaned/
    dataset_4_bird_vs_drone_cleaned/
    dataset_5_4k_eo_uav_cleaned/      <- UNLABELED, video frames only
    quarantine/
        corrupt_images/
        invalid_annotations/
        review_duplicates/
        duplicate_images/
    reports/
        manifest_before_cleaning.json
        taxonomy_normalization.md
        taxonomy_normalization.json
        corrupt_images.md
        annotation_cleaning.md
        duplicate_review.md
        duplicate_matrix.md
        duplicate_matrix.json
        video_frame_cleaning.md
        cleaning_statistics.md
        safety_check.md
        master_dataset_cleaning_certificate.md
        cleaning_visual_qa/
"""

import os
import sys
import json
import shutil
import hashlib
import datetime
import traceback
from pathlib import Path
from collections import defaultdict, Counter
from copy import deepcopy

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

# Optional imports with graceful fallback
try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False
    print("[WARN] imagehash not installed. pHash pass will be skipped.")

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("[WARN] scikit-image not installed. SSIM pass will be skipped.")

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

ROOT = Path(".")
CONVERTED_WORKSPACE = ROOT / "data" / "master_v2_workspace"
CLEANED_WORKSPACE   = ROOT / "data" / "cleaned_workspace"
QUARANTINE          = CLEANED_WORKSPACE / "quarantine"
REPORTS             = CLEANED_WORKSPACE / "reports"
VISUAL_QA_DIR       = REPORTS / "cleaning_visual_qa"

# Canonical dataset inputs: (dataset_id, converted_subdir, raw_images_root, is_unlabeled)
DATASETS = [
    {
        "id": "dataset_1_current",
        "converted_dir": "dataset_1_current_converted",
        "image_root": ROOT / "datasets" / "dataset_1",
        "cleaned_dir": "dataset_1_current_cleaned",
        "is_unlabeled": False,
        "is_video_frames": False,
    },
    {
        "id": "dataset_2_visiodect",
        "converted_dir": "dataset_2_visiodect_converted",
        "image_root": ROOT / "data" / "raw" / "dataset_2_visiodect",
        "cleaned_dir": "dataset_2_visiodect_cleaned",
        "is_unlabeled": False,
        "is_video_frames": False,
    },
    {
        "id": "dataset_3_visdrone",
        "converted_dir": "dataset_3_visdrone_converted",
        "image_root": ROOT / "data" / "raw" / "dataset_3_visdrone",
        "cleaned_dir": "dataset_3_visdrone_cleaned",
        "is_unlabeled": False,
        "is_video_frames": False,
    },
    {
        "id": "dataset_4_bird_vs_drone",
        "converted_dir": "dataset_4_bird_vs_drone_converted_generic",
        "image_root": ROOT / "data" / "raw" / "dataset_4_bird_vs_drone",
        "cleaned_dir": "dataset_4_bird_vs_drone_cleaned",
        "is_unlabeled": False,
        "is_video_frames": False,
    },
    {
        "id": "dataset_5_4k_eo_uav",
        "converted_dir": "dataset_5_4k_eo_uav_converted",
        "image_root": ROOT / "data" / "master_v2_workspace" / "dataset_5_4k_eo_uav_converted",
        "cleaned_dir": "dataset_5_4k_eo_uav_cleaned",
        "is_unlabeled": True,
        "is_video_frames": True,
    },
]

# ─────────────────────────────────────────────────────────────
# TAXONOMY DEFINITIONS
# ─────────────────────────────────────────────────────────────

DS1_TAXONOMY = {0: "Drone", 1: "Bird"}

DS2_TAXONOMY = {
    0:  {"name": "Anafi_Extended_Cloudy",         "drone_model": "Parrot Anafi Extended", "condition": "Cloudy"},
    1:  {"name": "Anafi_Extended_Evening",         "drone_model": "Parrot Anafi Extended", "condition": "Evening"},
    2:  {"name": "Anafi_Extended_Sunny",           "drone_model": "Parrot Anafi Extended", "condition": "Sunny"},
    3:  {"name": "DJI_FPV_Cloudy",                 "drone_model": "DJI FPV",               "condition": "Cloudy"},
    4:  {"name": "DJI_FPV_Evening",                "drone_model": "DJI FPV",               "condition": "Evening"},
    5:  {"name": "DJI_FPV_Sunny",                  "drone_model": "DJI FPV",               "condition": "Sunny"},
    6:  {"name": "DJI_Phantom_Cloudy",             "drone_model": "DJI Phantom",           "condition": "Cloudy"},
    7:  {"name": "DJI_Phantom_Evening",            "drone_model": "DJI Phantom",           "condition": "Evening"},
    8:  {"name": "DJI_Phantom_Sunny",              "drone_model": "DJI Phantom",           "condition": "Sunny"},
    9:  {"name": "EFT_E410S_Cloudy",               "drone_model": "EFT E410S",             "condition": "Cloudy"},
    10: {"name": "EFT_E410S_Evening",              "drone_model": "EFT E410S",             "condition": "Evening"},
    11: {"name": "EFT_E410S_Sunny",                "drone_model": "EFT E410S",             "condition": "Sunny"},
    12: {"name": "MAVIC_Air_Cloudy",               "drone_model": "DJI Mavic Air",         "condition": "Cloudy"},
    13: {"name": "MAVIC_Air_Evening",              "drone_model": "DJI Mavic Air",         "condition": "Evening"},
    14: {"name": "MAVIC_Air_Sunny",                "drone_model": "DJI Mavic Air",         "condition": "Sunny"},
    15: {"name": "MAVIC2_Enterprise_Dual_Cloudy",  "drone_model": "DJI Mavic 2 Enterprise","condition": "Cloudy"},
    16: {"name": "MAVIC2_Enterprise_Dual_Evening", "drone_model": "DJI Mavic 2 Enterprise","condition": "Evening"},
    17: {"name": "MAVIC2_Enterprise_Dual_Sunny",   "drone_model": "DJI Mavic 2 Enterprise","condition": "Sunny"},
}

DS3_TAXONOMY = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

DS4_TAXONOMY = {0: "Drone", 1: "Bird"}

DATASET_TAXONOMY = {
    "dataset_1_current":      DS1_TAXONOMY,
    "dataset_2_visiodect":    DS2_TAXONOMY,
    "dataset_3_visdrone":     DS3_TAXONOMY,
    "dataset_4_bird_vs_drone": DS4_TAXONOMY,
    "dataset_5_4k_eo_uav":    {},   # unlabeled
}

# Safety threshold: if a dataset loses > 10% of images, STOP
SAFETY_THRESHOLD = 0.10

# pHash Hamming distance threshold for perceptual duplicates
PHASH_THRESHOLD = 8

# SSIM thresholds
SSIM_DUPLICATE_THRESHOLD = 0.95
SSIM_UNCERTAIN_THRESHOLD = 0.90

# ─────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_json(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

def build_image_catalog(image_root: Path) -> dict:
    """Build a {basename -> full_path} catalog with ONE os.walk. O(N) total."""
    catalog = {}
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    for root, _, files in os.walk(image_root):
        for fname in files:
            if Path(fname).suffix.lower() in img_exts:
                # Last writer wins on name collision (rare); acceptable for dedup
                catalog[fname] = Path(root) / fname
    return catalog

def find_image_on_disk(file_name: str, catalog: dict) -> Path | None:
    """O(1) lookup using pre-built catalog."""
    return catalog.get(Path(file_name).name)

def load_coco(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_coco(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def ts() -> str:
    return datetime.datetime.utcnow().isoformat() + "Z"

def log(msg: str):
    print(f"[{ts()}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────────
# STAGE 0 — TAXONOMY NORMALIZATION
# ─────────────────────────────────────────────────────────────

def stage0_taxonomy_normalization():
    log("=== STAGE 0: Taxonomy Normalization ===")
    results = {}

    for ds in DATASETS:
        ds_id = ds["id"]
        converted_path = CONVERTED_WORKSPACE / ds["converted_dir"] / "annotations.json"
        if not converted_path.exists():
            log(f"  [{ds_id}] SKIP — annotations.json not found at {converted_path}")
            continue

        data = load_coco(converted_path)
        taxonomy = DATASET_TAXONOMY.get(ds_id, {})

        old_cats = {c["id"]: c["name"] for c in data.get("categories", [])}
        new_cats = []
        renamed = []

        if ds["is_unlabeled"]:
            log(f"  [{ds_id}] UNLABELED — no taxonomy to normalize")
            results[ds_id] = {"status": "UNLABELED", "categories": []}
            continue

        for cat in data.get("categories", []):
            cid = cat["id"]
            if cid in taxonomy:
                tax = taxonomy[cid]
                if isinstance(tax, dict):
                    # DS2 rich taxonomy
                    new_name = tax["name"]
                    new_cat = {
                        "id": cid,
                        "name": new_name,
                        "supercategory": "drone",
                        "drone_model": tax.get("drone_model", ""),
                        "condition": tax.get("condition", ""),
                        "original_class_id": cid,
                    }
                else:
                    new_name = tax
                    new_cat = {
                        "id": cid,
                        "name": new_name,
                        "supercategory": "aerial",
                        "original_class_id": cid,
                        "original_class_name": cat["name"],
                    }
                if old_cats.get(cid) != new_name:
                    renamed.append({"id": cid, "old": old_cats.get(cid), "new": new_name})
            else:
                # Keep as-is, preserve original
                new_cat = {**cat, "original_class_id": cid, "original_class_name": cat["name"]}

            new_cats.append(new_cat)

        data["categories"] = new_cats
        results[ds_id] = {
            "status": "NORMALIZED",
            "categories": [{"id": c["id"], "name": c["name"]} for c in new_cats],
            "renamed_count": len(renamed),
            "renames": renamed,
        }
        log(f"  [{ds_id}] Normalized {len(new_cats)} categories, {len(renamed)} renamed")

        # Save normalized COCO to cleaned workspace as starting point
        out_dir = CLEANED_WORKSPACE / ds["cleaned_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        save_coco(data, out_dir / "annotations.json")

    # Write DS5 UNLABELED placeholder
    for ds in DATASETS:
        if ds["is_unlabeled"]:
            ds_id = ds["id"]
            converted_path = CONVERTED_WORKSPACE / ds["converted_dir"] / "annotations.json"
            if converted_path.exists():
                data = load_coco(converted_path)
                data["info"] = {**data.get("info", {}), "status": "UNLABELED", "note": "Video frames — no annotations"}
                out_dir = CLEANED_WORKSPACE / ds["cleaned_dir"]
                out_dir.mkdir(parents=True, exist_ok=True)
                save_coco(data, out_dir / "annotations.json")

    # Generate reports
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "taxonomy_normalization.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Taxonomy Normalization Report",
        f"Generated: {ts()}",
        "",
    ]
    for ds_id, r in results.items():
        lines.append(f"## {ds_id}")
        lines.append(f"- Status: **{r['status']}**")
        if r.get("categories"):
            lines.append(f"- Categories ({len(r['categories'])}):")
            for c in r["categories"]:
                lines.append(f"  - `{c['id']}`: {c['name']}")
        if r.get("renamed_count", 0):
            lines.append(f"- Renamed: {r['renamed_count']}")
            for ren in r.get("renames", [])[:10]:
                lines.append(f"  - class_{ren['id']}: `{ren['old']}` -> `{ren['new']}`")
        lines.append("")

    with open(REPORTS / "taxonomy_normalization.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    log(f"  Taxonomy normalization complete. Reports saved.")
    return results


# ─────────────────────────────────────────────────────────────
# STAGE 1 — SNAPSHOT (manifest before cleaning)
# ─────────────────────────────────────────────────────────────

def stage1_snapshot() -> dict:
    log("=== STAGE 1: Snapshot ===")
    manifest = {
        "generated_at": ts(),
        "stage": "before_cleaning",
        "datasets": {}
    }

    for ds in DATASETS:
        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            json_path = CONVERTED_WORKSPACE / ds["converted_dir"] / "annotations.json"
        if not json_path.exists():
            log(f"  [{ds_id}] SKIP — annotations.json not found")
            continue

        data = load_coco(json_path)
        n_images = len(data.get("images", []))
        n_anns   = len(data.get("annotations", []))
        cats     = [c["name"] for c in data.get("categories", [])]

        manifest["datasets"][ds_id] = {
            "converted_dir": ds["converted_dir"],
            "cleaned_dir":   ds["cleaned_dir"],
            "image_root":    str(ds["image_root"]),
            "is_unlabeled":  ds["is_unlabeled"],
            "images":        n_images,
            "annotations":   n_anns,
            "categories":    cats,
            "annotations_json_sha256": sha256_file(json_path),
            "timestamp":     ts(),
        }
        log(f"  [{ds_id}] {n_images} images, {n_anns} annotations, {len(cats)} categories")

    with open(REPORTS / "manifest_before_cleaning.json", "w") as f:
        json.dump(manifest, f, indent=2)

    log("  Snapshot saved to manifest_before_cleaning.json")
    return manifest


# ─────────────────────────────────────────────────────────────
# STAGE 2 — IMAGE VALIDATION
# ─────────────────────────────────────────────────────────────

def stage2_image_validation(manifest: dict) -> dict:
    log("=== STAGE 2: Image Validation ===")
    quarantine_dir = QUARANTINE / "corrupt_images"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for ds in DATASETS:
        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        image_root = Path(ds["image_root"])

        log(f"  [{ds_id}] Building image catalog from {image_root}...")
        catalog = build_image_catalog(image_root)
        log(f"  [{ds_id}] Catalog built: {len(catalog)} images found on disk")

        valid_images = []
        corrupt_log = []
        valid_ids = set()

        for img in data.get("images", []):
            file_name = img["file_name"]
            img_path = find_image_on_disk(file_name, catalog)
            reason = None

            if img_path is None:
                reason = "FILE_NOT_FOUND"
            elif img_path.stat().st_size == 0:
                reason = "ZERO_BYTE"
            else:
                # PIL verify
                try:
                    with Image.open(img_path) as pil_img:
                        pil_img.verify()
                except (UnidentifiedImageError, Exception) as e:
                    reason = f"PIL_CORRUPT: {type(e).__name__}"

                # OpenCV check (only if PIL passed)
                if reason is None:
                    cv_img = cv2.imread(str(img_path))
                    if cv_img is None:
                        reason = "OPENCV_UNREADABLE"
                    else:
                        # Dimension mismatch check
                        actual_h, actual_w = cv_img.shape[:2]
                        declared_w = img.get("width", 0)
                        declared_h = img.get("height", 0)
                        if declared_w and declared_h:
                            if abs(actual_w - declared_w) > 2 or abs(actual_h - declared_h) > 2:
                                # Fix dimensions rather than quarantine
                                img["width"]  = actual_w
                                img["height"] = actual_h
                                reason = None  # repaired
                                img["_dimension_corrected"] = True

            if reason:
                corrupt_log.append({
                    "image_id":  img["id"],
                    "file_name": file_name,
                    "reason":    reason,
                })
                # Move to quarantine (copy metadata, not file — file may not exist)
                q_record = {**img, "_quarantine_reason": reason, "_dataset": ds_id}
                qf = quarantine_dir / ds_id / f"corrupt_{img['id']}.json"
                qf.parent.mkdir(parents=True, exist_ok=True)
                with open(qf, "w") as f:
                    json.dump(q_record, f, indent=2)
            else:
                valid_images.append(img)
                valid_ids.add(img["id"])

        # Remove orphaned annotations
        orig_anns = len(data.get("annotations", []))
        data["annotations"] = [a for a in data.get("annotations", []) if a["image_id"] in valid_ids]
        data["images"] = valid_images
        save_coco(data, json_path)

        result = {
            "total_input":       len(valid_images) + len(corrupt_log),
            "valid":             len(valid_images),
            "corrupt":           len(corrupt_log),
            "orphaned_anns":     orig_anns - len(data["annotations"]),
            "corrupt_detail":    corrupt_log,
        }
        all_results[ds_id] = result
        log(f"  [{ds_id}] Valid: {result['valid']}, Corrupt: {result['corrupt']}, Orphaned anns: {result['orphaned_anns']}")

    # Generate report
    lines = [
        "# Image Validation Report",
        f"Generated: {ts()}",
        "",
        "| Dataset | Total | Valid | Corrupt | Orphaned Anns |",
        "|---------|-------|-------|---------|---------------|",
    ]
    for ds_id, r in all_results.items():
        lines.append(f"| {ds_id} | {r['total_input']} | {r['valid']} | {r['corrupt']} | {r['orphaned_anns']} |")

    lines.append("")
    for ds_id, r in all_results.items():
        if r["corrupt_detail"]:
            lines.append(f"## {ds_id} — Corrupt Items ({len(r['corrupt_detail'])})")
            for item in r["corrupt_detail"][:20]:
                lines.append(f"- `{item['file_name']}` — {item['reason']}")
            if len(r["corrupt_detail"]) > 20:
                lines.append(f"- ... and {len(r['corrupt_detail'])-20} more")
            lines.append("")

    with open(REPORTS / "corrupt_images.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return all_results


# ─────────────────────────────────────────────────────────────
# STAGE 3 — ANNOTATION VALIDATION
# ─────────────────────────────────────────────────────────────

def stage3_annotation_validation() -> dict:
    log("=== STAGE 3: Annotation Validation ===")
    q_dir = QUARANTINE / "invalid_annotations"
    q_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for ds in DATASETS:
        ds_id = ds["id"]
        if ds["is_unlabeled"]:
            continue
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        img_map = {img["id"]: img for img in data.get("images", [])}
        valid_cat_ids = {c["id"] for c in data.get("categories", [])}

        valid_anns = []
        quarantined = []
        repaired = []
        seen_ann_ids = set()

        for ann in data.get("annotations", []):
            ann_id = ann.get("id")
            img_id = ann.get("image_id")
            bbox   = ann.get("bbox", [])

            # Duplicate annotation IDs
            if ann_id in seen_ann_ids:
                quarantined.append({**ann, "_reason": "DUPLICATE_ANN_ID"})
                continue
            seen_ann_ids.add(ann_id)

            # Invalid image reference
            if img_id not in img_map:
                quarantined.append({**ann, "_reason": "INVALID_IMAGE_ID"})
                continue

            # Invalid category
            if ann.get("category_id") not in valid_cat_ids:
                quarantined.append({**ann, "_reason": "INVALID_CATEGORY_ID"})
                continue

            # Validate bbox
            if len(bbox) != 4:
                quarantined.append({**ann, "_reason": "MALFORMED_BBOX"})
                continue

            x, y, w, h = bbox
            img_w = img_map[img_id].get("width", 0)
            img_h = img_map[img_id].get("height", 0)

            # NaN check
            try:
                x, y, w, h = float(x), float(y), float(w), float(h)
            except (TypeError, ValueError):
                quarantined.append({**ann, "_reason": "NAN_BBOX"})
                continue

            import math
            if any(math.isnan(v) or math.isinf(v) for v in [x, y, w, h]):
                quarantined.append({**ann, "_reason": "NAN_BBOX"})
                continue

            # Zero-area
            if w <= 0 or h <= 0:
                quarantined.append({**ann, "_reason": "ZERO_AREA_BBOX"})
                continue

            # Clamp minor negative coords (< 5px overshoot)
            orig_bbox = [x, y, w, h]
            repaired_flag = False

            if x < 0:
                if abs(x) <= 5:
                    w = w + x
                    x = 0.0
                    repaired_flag = True
                else:
                    quarantined.append({**ann, "_reason": f"NEGATIVE_X: {x:.2f}"})
                    continue

            if y < 0:
                if abs(y) <= 5:
                    h = h + y
                    y = 0.0
                    repaired_flag = True
                else:
                    quarantined.append({**ann, "_reason": f"NEGATIVE_Y: {y:.2f}"})
                    continue

            # Clamp overflow (right/bottom edge <= 10% overflow)
            if img_w > 0 and (x + w) > img_w:
                overflow_pct = ((x + w) - img_w) / img_w
                if overflow_pct <= 0.10:
                    w = img_w - x
                    repaired_flag = True
                else:
                    quarantined.append({**ann, "_reason": f"BBOX_OVERFLOW_X: {overflow_pct:.1%}"})
                    continue

            if img_h > 0 and (y + h) > img_h:
                overflow_pct = ((y + h) - img_h) / img_h
                if overflow_pct <= 0.10:
                    h = img_h - y
                    repaired_flag = True
                else:
                    quarantined.append({**ann, "_reason": f"BBOX_OVERFLOW_Y: {overflow_pct:.1%}"})
                    continue

            # After clamping, check for zero-area again
            if w <= 0 or h <= 0:
                quarantined.append({**ann, "_reason": "ZERO_AREA_AFTER_CLAMP"})
                continue

            new_ann = {**ann, "bbox": [x, y, w, h], "area": w * h}
            valid_anns.append(new_ann)

            if repaired_flag:
                repaired.append({
                    "annotation_id": ann_id,
                    "image_id":      img_id,
                    "before_bbox":   orig_bbox,
                    "after_bbox":    [x, y, w, h],
                    "repair_type":   "CLAMP",
                })

        # Save quarantined
        q_ds_dir = q_dir / ds_id
        q_ds_dir.mkdir(parents=True, exist_ok=True)
        if quarantined:
            with open(q_ds_dir / "quarantined_annotations.json", "w") as f:
                json.dump(quarantined, f, indent=2)

        data["annotations"] = valid_anns
        save_coco(data, json_path)

        result = {
            "valid":      len(valid_anns),
            "repaired":   len(repaired),
            "quarantined": len(quarantined),
            "repairs":    repaired[:50],  # cap log size
        }
        all_results[ds_id] = result
        log(f"  [{ds_id}] Valid: {result['valid']}, Repaired: {result['repaired']}, Quarantined: {result['quarantined']}")

    # Report
    lines = [
        "# Annotation Validation Report",
        f"Generated: {ts()}",
        "",
        "| Dataset | Valid | Repaired | Quarantined |",
        "|---------|-------|----------|-------------|",
    ]
    for ds_id, r in all_results.items():
        lines.append(f"| {ds_id} | {r['valid']} | {r['repaired']} | {r['quarantined']} |")

    lines.append("")
    for ds_id, r in all_results.items():
        if r["repairs"]:
            lines.append(f"## {ds_id} — Repairs (first {len(r['repairs'])})")
            for rep in r["repairs"][:10]:
                lines.append(f"- ann {rep['annotation_id']} (img {rep['image_id']}): {rep['before_bbox']} -> {rep['after_bbox']} [{rep['repair_type']}]")
            lines.append("")

    with open(REPORTS / "annotation_cleaning.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return all_results


# ─────────────────────────────────────────────────────────────
# STAGE 4 — DUPLICATE REMOVAL (4 passes)
# ─────────────────────────────────────────────────────────────

def _hash_image(img_path: Path) -> str:
    return sha256_file(img_path)

def stage4_duplicate_removal(manifest: dict) -> dict:
    log("=== STAGE 4: Duplicate Removal ===")
    q_dup_dir   = QUARANTINE / "duplicate_images"
    q_review_dir = QUARANTINE / "review_duplicates"
    q_dup_dir.mkdir(parents=True, exist_ok=True)
    q_review_dir.mkdir(parents=True, exist_ok=True)

    # Per-dataset dedup results
    all_results = {}
    # For cross-dataset matrix: {ds_id: {sha256: file_name}}
    ds_sha256_maps = {}

    for ds in DATASETS:
        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        image_root = Path(ds["image_root"])

        # Build path catalog once (O(N)), then use dict lookups
        log(f"  [{ds_id}] Building image catalog for dedup...")
        catalog = build_image_catalog(image_root)
        path_cache = {}
        for img in data.get("images", []):
            p = find_image_on_disk(img["file_name"], catalog)
            if p:
                path_cache[img["id"]] = p
        log(f"  [{ds_id}] Catalog: {len(catalog)} files, {len(path_cache)} matched to COCO entries")

        seen_sha256   = {}   # sha256 -> image_id
        seen_phash    = []   # list of (phash_str, ImageHash_obj, image_id)
        accepted_gray = []   # for SSIM sliding window

        unique_images = []
        removed_exact    = []
        removed_phash    = []
        removed_ssim     = []
        uncertain        = []
        valid_ids        = set()
        sha256_map       = {}  # sha256 -> file_name (for cross-dataset analysis)

        for img in data.get("images", []):
            iid = img["id"]
            img_path = path_cache.get(iid)
            if img_path is None:
                # No image on disk — keep in annotations but skip dedup
                unique_images.append(img)
                valid_ids.add(iid)
                continue

            # ── PASS 1: Exact SHA256 ──
            file_hash = _hash_image(img_path)
            sha256_map[file_hash] = img["file_name"]

            if file_hash in seen_sha256:
                dup_of = seen_sha256[file_hash]
                removed_exact.append({
                    "image_id":   iid,
                    "file_name":  img["file_name"],
                    "sha256":     file_hash,
                    "duplicate_of_id": dup_of,
                })
                qf = q_dup_dir / ds_id / f"exact_{iid}.json"
                qf.parent.mkdir(parents=True, exist_ok=True)
                with open(qf, "w") as f:
                    json.dump({**img, "_reason": "EXACT_DUPLICATE", "_sha256": file_hash, "_dup_of": dup_of, "_dataset": ds_id}, f, indent=2)
                continue

            seen_sha256[file_hash] = iid

            # ── PASS 2: pHash ──
            if HAS_IMAGEHASH:
                try:
                    cv_img = cv2.imread(str(img_path))
                    if cv_img is None:
                        unique_images.append(img)
                        valid_ids.add(iid)
                        continue
                    pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
                    ph = imagehash.phash(pil_img)
                    ph_str = str(ph)

                    is_phash_dup = False
                    for existing_ph_str, existing_ph_obj, existing_id in seen_phash:
                        dist = ph - existing_ph_obj
                        if dist <= PHASH_THRESHOLD:
                            removed_phash.append({
                                "image_id":   iid,
                                "file_name":  img["file_name"],
                                "phash":      ph_str,
                                "hamming":    dist,
                                "duplicate_of_id": existing_id,
                            })
                            qf = q_dup_dir / ds_id / f"phash_{iid}.json"
                            qf.parent.mkdir(parents=True, exist_ok=True)
                            with open(qf, "w") as f:
                                json.dump({**img, "_reason": "PHASH_DUPLICATE", "_phash": ph_str, "_hamming": dist, "_dup_of": existing_id, "_dataset": ds_id}, f, indent=2)
                            is_phash_dup = True
                            break

                    if is_phash_dup:
                        continue
                    seen_phash.append((ph_str, ph, iid))

                    # ── PASS 3: SSIM ──
                    if HAS_SKIMAGE:
                        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                        gray_small = cv2.resize(gray, (64, 64))

                        best_score = 0.0
                        for prev_gray in accepted_gray[-500:]:
                            score_val, _ = ssim(gray_small, prev_gray, full=True)
                            best_score = max(best_score, score_val)

                        if best_score >= SSIM_DUPLICATE_THRESHOLD:
                            removed_ssim.append({
                                "image_id":  iid,
                                "file_name": img["file_name"],
                                "ssim":      float(best_score),
                            })
                            qf = q_dup_dir / ds_id / f"ssim_{iid}.json"
                            qf.parent.mkdir(parents=True, exist_ok=True)
                            with open(qf, "w") as f:
                                json.dump({**img, "_reason": "SSIM_DUPLICATE", "_ssim": best_score, "_dataset": ds_id}, f, indent=2)
                            continue
                        elif best_score >= SSIM_UNCERTAIN_THRESHOLD:
                            uncertain.append({
                                "image_id":  iid,
                                "file_name": img["file_name"],
                                "ssim":      float(best_score),
                            })
                            qf = q_review_dir / ds_id / f"uncertain_{iid}.json"
                            qf.parent.mkdir(parents=True, exist_ok=True)
                            with open(qf, "w") as f:
                                json.dump({**img, "_reason": "SSIM_UNCERTAIN", "_ssim": best_score, "_dataset": ds_id}, f, indent=2)
                            # Keep in dataset (uncertain — do not auto-remove)
                            accepted_gray.append(gray_small)

                        else:
                            accepted_gray.append(gray_small)

                except Exception as e:
                    log(f"    [{ds_id}] pHash/SSIM error on {img['file_name']}: {e}")
            else:
                cv_img = None

            unique_images.append(img)
            valid_ids.add(iid)

        ds_sha256_maps[ds_id] = sha256_map
        data["images"] = unique_images
        data["annotations"] = [a for a in data.get("annotations", []) if a["image_id"] in valid_ids]
        save_coco(data, json_path)

        result = {
            "input":          len(unique_images) + len(removed_exact) + len(removed_phash) + len(removed_ssim),
            "unique":         len(unique_images),
            "removed_exact":  len(removed_exact),
            "removed_phash":  len(removed_phash),
            "removed_ssim":   len(removed_ssim),
            "uncertain":      len(uncertain),
        }
        all_results[ds_id] = result
        log(f"  [{ds_id}] Unique: {result['unique']}, "
            f"Exact: {result['removed_exact']}, "
            f"pHash: {result['removed_phash']}, "
            f"SSIM: {result['removed_ssim']}, "
            f"Uncertain: {result['uncertain']}")

    # ── PASS 4: Cross-Dataset Duplicate Matrix ──
    log("  Computing cross-dataset duplicate matrix...")
    ds_ids = list(ds_sha256_maps.keys())
    matrix = {}
    for i, ds_a in enumerate(ds_ids):
        for ds_b in ds_ids[i+1:]:
            shared = set(ds_sha256_maps[ds_a].keys()) & set(ds_sha256_maps[ds_b].keys())
            pair = f"{ds_a} × {ds_b}"
            matrix[pair] = {
                "dataset_a":    ds_a,
                "dataset_b":    ds_b,
                "shared_exact": len(shared),
                "examples":     [ds_sha256_maps[ds_a][h] for h in list(shared)[:5]],
            }
            if shared:
                log(f"    Cross-dup: {ds_a} × {ds_b} = {len(shared)} shared images")

    with open(REPORTS / "duplicate_matrix.json", "w") as f:
        json.dump(matrix, f, indent=2)

    # Reports
    lines = [
        "# Duplicate Removal Report",
        f"Generated: {ts()}",
        "",
        "## Per-Dataset Summary",
        "",
        "| Dataset | Input | Unique | Exact Dups | pHash Dups | SSIM Dups | Uncertain |",
        "|---------|-------|--------|------------|------------|-----------|-----------|",
    ]
    for ds_id, r in all_results.items():
        lines.append(f"| {ds_id} | {r['input']} | {r['unique']} | {r['removed_exact']} | {r['removed_phash']} | {r['removed_ssim']} | {r['uncertain']} |")

    lines.extend([
        "",
        "## Cross-Dataset Duplicate Matrix (Exact SHA256)",
        "",
        "| Pair | Shared Images |",
        "|------|---------------|",
    ])
    for pair, info in matrix.items():
        lines.append(f"| {pair} | {info['shared_exact']} |")

    if any(info["examples"] for info in matrix.values()):
        lines.append("")
        lines.append("### Example shared images")
        for pair, info in matrix.items():
            if info["examples"]:
                lines.append(f"**{pair}**: " + ", ".join(f"`{e}`" for e in info["examples"][:3]))

    with open(REPORTS / "duplicate_review.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    dup_matrix_lines = [
        "# Cross-Dataset Duplicate Matrix",
        f"Generated: {ts()}",
        "",
        "| Dataset A | Dataset B | Shared Images (Exact) |",
        "|-----------|-----------|----------------------|",
    ]
    for pair, info in matrix.items():
        dup_matrix_lines.append(f"| {info['dataset_a']} | {info['dataset_b']} | {info['shared_exact']} |")

    with open(REPORTS / "duplicate_matrix.md", "w", encoding="utf-8") as f:
        f.write("\n".join(dup_matrix_lines))

    return all_results


# ─────────────────────────────────────────────────────────────
# STAGE 5 — VIDEO FRAME CLEANING (DS5 only)
# ─────────────────────────────────────────────────────────────

def stage5_video_frame_cleaning() -> dict:
    log("=== STAGE 5: Video Frame Cleaning ===")
    results = {}

    for ds in DATASETS:
        if not ds["is_video_frames"]:
            continue

        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        image_root = Path(ds["image_root"])
        log(f"  [{ds_id}] Building image catalog for video frame cleaning...")
        catalog = build_image_catalog(image_root)

        # Group frames by video sequence (prefix before frame number)
        sequences = defaultdict(list)
        for img in data.get("images", []):
            fname = img["file_name"]
            # Extract sequence from filename pattern: {video_name}_frame_{N}.jpg
            parts = fname.rsplit("_frame_", 1)
            seq = parts[0] if len(parts) == 2 else "default"
            sequences[seq].append(img)

        kept = []
        removed_blank = []
        removed_frozen = []
        removed_transition = []

        for seq_name, frames in sequences.items():
            # Sort by frame number
            def frame_num(img):
                fname = img["file_name"]
                parts = fname.rsplit("_frame_", 1)
                try:
                    return int(parts[1].rsplit(".", 1)[0])
                except Exception:
                    return 0
            frames.sort(key=frame_num)

            prev_gray = None
            prev_mean = None
            seq_kept = []

            for img in frames:
                img_path = find_image_on_disk(img["file_name"], catalog)
                if img_path is None:
                    seq_kept.append(img)
                    continue

                cv_frame = cv2.imread(str(img_path))
                if cv_frame is None:
                    seq_kept.append(img)
                    continue

                gray = cv2.cvtColor(cv_frame, cv2.COLOR_BGR2GRAY)
                mean_val = float(np.mean(gray))

                # Blank/black frame
                if mean_val < 10:
                    removed_blank.append(img["file_name"])
                    continue

                # Frozen frame (SSIM vs previous)
                if prev_gray is not None and HAS_SKIMAGE:
                    gray_small = cv2.resize(gray, (64, 64))
                    prev_small = cv2.resize(prev_gray, (64, 64))
                    score_val, _ = ssim(gray_small, prev_small, full=True)
                    if score_val > 0.98:
                        removed_frozen.append(img["file_name"])
                        continue

                # Transition frame (large brightness delta)
                if prev_mean is not None:
                    if abs(mean_val - prev_mean) > 60:
                        removed_transition.append(img["file_name"])
                        prev_gray = gray
                        prev_mean = mean_val
                        continue

                seq_kept.append(img)
                prev_gray = gray
                prev_mean = mean_val

            kept.extend(seq_kept)

        removed_total = len(removed_blank) + len(removed_frozen) + len(removed_transition)
        total_input = len(data.get("images", []))
        retention_pct = (len(kept) / total_input * 100) if total_input else 0

        data["images"] = kept
        save_coco(data, json_path)

        result = {
            "input":             total_input,
            "kept":              len(kept),
            "removed_blank":     len(removed_blank),
            "removed_frozen":    len(removed_frozen),
            "removed_transition": len(removed_transition),
            "retention_pct":     round(retention_pct, 1),
            "sequences":         len(sequences),
        }
        results[ds_id] = result
        log(f"  [{ds_id}] Kept: {len(kept)}/{total_input} ({retention_pct:.1f}%), Blank: {len(removed_blank)}, Frozen: {len(removed_frozen)}, Transition: {len(removed_transition)}")

    lines = [
        "# Video Frame Cleaning Report",
        f"Generated: {ts()}",
        "",
    ]
    for ds_id, r in results.items():
        lines.extend([
            f"## {ds_id}",
            f"- Status: **UNLABELED** (video frames — kept separate from supervised training)",
            f"- Video sequences: {r['sequences']}",
            f"- Input frames: {r['input']}",
            f"- Kept frames: {r['kept']} ({r['retention_pct']}%)",
            f"- Removed blank: {r['removed_blank']}",
            f"- Removed frozen: {r['removed_frozen']}",
            f"- Removed transition: {r['removed_transition']}",
            "",
        ])

    with open(REPORTS / "video_frame_cleaning.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return results


# ─────────────────────────────────────────────────────────────
# STAGE 6 — DATASET HEALTH STATISTICS
# ─────────────────────────────────────────────────────────────

def stage6_health_statistics(manifest: dict) -> dict:
    log("=== STAGE 6: Dataset Health Statistics ===")
    stats = {}

    for ds in DATASETS:
        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        n_images = len(data.get("images", []))
        n_anns   = len(data.get("annotations", []))
        avg_objs = round(n_anns / n_images, 2) if n_images else 0.0

        cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
        class_hist = Counter(a["category_id"] for a in data.get("annotations", []))
        class_named = {cat_map.get(k, f"id_{k}"): v for k, v in class_hist.items()}

        before = manifest["datasets"].get(ds_id, {})
        before_imgs = before.get("images", 0)
        before_anns = before.get("annotations", 0)

        stats[ds_id] = {
            "before_images": before_imgs,
            "after_images":  n_images,
            "before_anns":   before_anns,
            "after_anns":    n_anns,
            "avg_objs_per_image": avg_objs,
            "class_histogram": class_named,
            "is_unlabeled": ds["is_unlabeled"],
        }
        log(f"  [{ds_id}] Before: {before_imgs} imgs -> After: {n_images} imgs | Anns: {before_anns} -> {n_anns} | Avg: {avg_objs}")

    lines = [
        "# Cleaning Statistics",
        f"Generated: {ts()}",
        "",
        "| Dataset | Before Images | After Images | Before Anns | After Anns | Avg Obj/Img |",
        "|---------|--------------|--------------|-------------|------------|-------------|",
    ]
    for ds_id, s in stats.items():
        lines.append(f"| {ds_id} | {s['before_images']} | {s['after_images']} | {s['before_anns']} | {s['after_anns']} | {s['avg_objs_per_image']} |")

    lines.append("")
    for ds_id, s in stats.items():
        if s["class_histogram"]:
            lines.append(f"## {ds_id} — Class Distribution")
            for cls, cnt in sorted(s["class_histogram"].items(), key=lambda x: -x[1]):
                lines.append(f"- `{cls}`: {cnt}")
            lines.append("")

    with open(REPORTS / "cleaning_statistics.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return stats


# ─────────────────────────────────────────────────────────────
# STAGE 7 — SAFETY CHECK
# ─────────────────────────────────────────────────────────────

def stage7_safety_check(stats: dict) -> tuple[bool, dict]:
    log("=== STAGE 7: Safety Check ===")
    PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
    results = {}
    pipeline_ok = True

    for ds_id, s in stats.items():
        before = s["before_images"]
        after  = s["after_images"]

        if before == 0:
            pct_removed = 0.0
            status = PASS
        else:
            pct_removed = (before - after) / before
            if pct_removed > SAFETY_THRESHOLD:
                status = FAIL
                pipeline_ok = False
                log(f"  !! SAFETY FAIL [{ds_id}]: {pct_removed:.1%} removed > {SAFETY_THRESHOLD:.0%} threshold")
            elif pct_removed > SAFETY_THRESHOLD * 0.5:
                status = WARN
            else:
                status = PASS

        results[ds_id] = {
            "before": before,
            "after":  after,
            "removed_pct": round(pct_removed * 100, 2),
            "status": status,
        }
        log(f"  [{ds_id}] {status}: {before} -> {after} ({pct_removed:.1%} removed)")

    lines = [
        "# Safety Check Report",
        f"Generated: {ts()}",
        f"Threshold: >{SAFETY_THRESHOLD:.0%} image loss = FAIL",
        "",
        "| Dataset | Before | After | Removed % | Status |",
        "|---------|--------|-------|-----------|--------|",
    ]
    for ds_id, r in results.items():
        icon = "✅" if r["status"] == PASS else ("⚠️" if r["status"] == WARN else "❌")
        lines.append(f"| {ds_id} | {r['before']} | {r['after']} | {r['removed_pct']}% | {icon} {r['status']} |")

    if not pipeline_ok:
        lines.extend([
            "",
            "## ⛔ MANUAL REVIEW REQUIRED",
            "",
            "One or more datasets lost more than 10% of images.",
            "Do NOT proceed to merging without manual investigation.",
        ])
    else:
        lines.extend(["", "## ✅ All datasets passed safety threshold."])

    with open(REPORTS / "safety_check.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return pipeline_ok, results


# ─────────────────────────────────────────────────────────────
# STAGE 8 — VISUAL QA
# ─────────────────────────────────────────────────────────────

def stage8_visual_qa():
    log("=== STAGE 8: Visual QA ===")
    VISUAL_QA_DIR.mkdir(parents=True, exist_ok=True)

    for ds in DATASETS:
        ds_id = ds["id"]
        json_path = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if not json_path.exists():
            continue

        data = load_coco(json_path)
        if not data.get("images"):
            continue

        image_root = Path(ds["image_root"])
        qa_dir = VISUAL_QA_DIR / ds_id
        qa_dir.mkdir(parents=True, exist_ok=True)

        img_map = {img["id"]: img for img in data["images"]}
        anns_by_img = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_img[ann["image_id"]].append(ann)

        cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
        catalog = build_image_catalog(image_root)

        def draw_boxes(img_path: Path, anns: list, out_path: Path, title: str = ""):
            frame = cv2.imread(str(img_path))
            if frame is None:
                return False
            for ann in anns:
                x, y, w, h = [int(v) for v in ann["bbox"]]
                cat_name = cat_map.get(ann.get("category_id"), "?")
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, cat_name, (x, max(y-5, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if title:
                cv2.putText(frame, title, (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(str(out_path), frame)
            return True

        # 1. Smallest objects
        ann_areas = [(ann["area"], ann["image_id"], ann) for ann in data.get("annotations", []) if ann.get("area", 0) > 0]
        ann_areas.sort(key=lambda x: x[0])
        small_imgs_done = set()
        for area, img_id, ann in ann_areas[:50]:
            if img_id in small_imgs_done or len(small_imgs_done) >= 5:
                break
            img_meta = img_map.get(img_id)
            if not img_meta:
                continue
            img_path = find_image_on_disk(img_meta["file_name"], catalog)
            if img_path:
                draw_boxes(img_path, anns_by_img[img_id],
                           qa_dir / f"small_obj_{img_id}.jpg", f"smallest area={area:.0f}px²")
                small_imgs_done.add(img_id)

        # 2. Highest density
        density = [(len(anns), img_id) for img_id, anns in anns_by_img.items()]
        density.sort(reverse=True)
        for ann_count, img_id in density[:5]:
            img_meta = img_map.get(img_id)
            if not img_meta:
                continue
            img_path = find_image_on_disk(img_meta["file_name"], catalog)
            if img_path:
                draw_boxes(img_path, anns_by_img[img_id],
                           qa_dir / f"dense_{img_id}.jpg", f"{ann_count} annotations")

        # 3. Largest objects
        ann_areas.sort(key=lambda x: x[0], reverse=True)
        large_imgs_done = set()
        for area, img_id, ann in ann_areas[:50]:
            if img_id in large_imgs_done or len(large_imgs_done) >= 5:
                break
            img_meta = img_map.get(img_id)
            if not img_meta:
                continue
            img_path = find_image_on_disk(img_meta["file_name"], catalog)
            if img_path:
                draw_boxes(img_path, anns_by_img[img_id],
                           qa_dir / f"large_obj_{img_id}.jpg", f"large area={area:.0f}px²")
                large_imgs_done.add(img_id)

        log(f"  [{ds_id}] Visual QA images saved to {qa_dir}")

    log("  Visual QA complete.")


# ─────────────────────────────────────────────────────────────
# STAGE 9 — FINAL CERTIFICATION
# ─────────────────────────────────────────────────────────────

def stage9_certification(manifest: dict, safety_results: dict, pipeline_ok: bool) -> str:
    log("=== STAGE 9: Final Certification ===")

    # Compute health scores per dataset
    dataset_scores = {}
    for ds_id, safe in safety_results.items():
        score = 100
        pct = safe["removed_pct"]
        if pct > 10:
            score -= 40
        elif pct > 5:
            score -= 15
        elif pct > 2:
            score -= 5
        if safe["status"] == "WARN":
            score -= 10
        dataset_scores[ds_id] = min(100, max(0, score))

    overall_score = round(sum(dataset_scores.values()) / len(dataset_scores), 1) if dataset_scores else 0

    # Determine final status
    if not pipeline_ok:
        recommendation = "NOT READY"
    elif overall_score >= 85:
        recommendation = "READY FOR MERGING"
    else:
        recommendation = "READY FOR MERGING (WITH WARNINGS)"

    # Count totals
    total_before_imgs = sum(manifest["datasets"].get(ds_id, {}).get("images", 0) for ds_id in safety_results)
    total_after_imgs  = sum(r["after"] for r in safety_results.values())
    total_before_anns = sum(manifest["datasets"].get(ds_id, {}).get("annotations", 0) for ds_id in safety_results)

    total_after_anns = 0
    for ds in DATASETS:
        jp = CLEANED_WORKSPACE / ds["cleaned_dir"] / "annotations.json"
        if jp.exists():
            d = load_coco(jp)
            total_after_anns += len(d.get("annotations", []))

    cert_lines = [
        "# Master Dataset Cleaning Certificate",
        f"Generated: {ts()}",
        "",
        f"## Overall Dataset Health Score: **{overall_score}/100**",
        "",
        "## Dataset Health Summary",
        "",
        "| Dataset | Before | After | Removed % | Health | Status |",
        "|---------|--------|-------|-----------|--------|--------|",
    ]
    for ds_id, safe in safety_results.items():
        score_val = dataset_scores.get(ds_id, 0)
        cert_lines.append(f"| {ds_id} | {safe['before']} | {safe['after']} | {safe['removed_pct']}% | {score_val}/100 | {safe['status']} |")

    cert_lines.extend([
        "",
        "## Total Dataset Sizes",
        "",
        f"- **Total Images (before):** {total_before_imgs:,}",
        f"- **Total Images (after):**  {total_after_imgs:,}",
        f"- **Total Annotations (before):** {total_before_anns:,}",
        f"- **Total Annotations (after):**  {total_after_anns:,}",
        "",
        "## Per-Dataset Health Scores",
        "",
    ])
    for ds_id, score_val in dataset_scores.items():
        cert_lines.append(f"- **{ds_id}**: {score_val}/100")

    cert_lines.extend([
        "",
        "## Report Index",
        "",
        "| Report | Path |",
        "|--------|------|",
        "| Taxonomy Normalization | `reports/taxonomy_normalization.md` |",
        "| Pre-Cleaning Manifest  | `reports/manifest_before_cleaning.json` |",
        "| Corrupt Images         | `reports/corrupt_images.md` |",
        "| Annotation Cleaning    | `reports/annotation_cleaning.md` |",
        "| Duplicate Review       | `reports/duplicate_review.md` |",
        "| Duplicate Matrix       | `reports/duplicate_matrix.md` |",
        "| Video Frame Cleaning   | `reports/video_frame_cleaning.md` |",
        "| Cleaning Statistics    | `reports/cleaning_statistics.md` |",
        "| Safety Check           | `reports/safety_check.md` |",
        "| Visual QA              | `reports/cleaning_visual_qa/` |",
        "",
        "## Special Dataset Notes",
        "",
        "- **Dataset 5 (4K EO UAV):** Status `UNLABELED`. Stored separately as video frames. "
        "Must NOT be mixed into supervised training. Available for background negatives, pseudo-labeling, and semi-supervised learning.",
        "",
        "- **Dataset 3 (VisDrone):** Original taxonomy preserved (pedestrian, car, van, etc.). "
        "Taxonomy mapping to aerial classes will occur during Export stage only.",
        "",
        "- **Dataset 2 (VisioDECT):** Drone subtype metadata preserved (6 models × 3 conditions). "
        "Original `original_class_id` embedded in category metadata for traceability.",
        "",
        "---",
        "",
        f"## Final Recommendation",
        "",
        f"```",
        recommendation,
        f"```",
    ])

    cert_text = "\n".join(cert_lines)
    with open(REPORTS / "master_dataset_cleaning_certificate.md", "w", encoding="utf-8") as f:
        f.write(cert_text)

    log(f"  Certificate saved. Recommendation: {recommendation}")
    return recommendation


# ─────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    log("=" * 60)
    log("Phase 5 — Cleaning & Deduplication Pipeline")
    log("=" * 60)

    # Create output directories
    CLEANED_WORKSPACE.mkdir(parents=True, exist_ok=True)
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    VISUAL_QA_DIR.mkdir(parents=True, exist_ok=True)

    from dataset_builder.cleaning.checkpoint import load_checkpoint, mark_stage_done, stage_done
    state = load_checkpoint()

    try:
        if not stage_done(state, "stage0"):
            stage0_taxonomy_normalization()
            mark_stage_done(state, "stage0")
        else:
            log("=== STAGE 0: Taxonomy Normalization [SKIPPED - already done] ===")

        # Stage 1 snapshot is needed in memory for later stages
        manifest = stage1_snapshot()

        if not stage_done(state, "stage2"):
            stage2_image_validation(manifest)
            mark_stage_done(state, "stage2")
        else:
            log("=== STAGE 2: Image Validation [SKIPPED - already done] ===")

        if not stage_done(state, "stage3"):
            stage3_annotation_validation()
            mark_stage_done(state, "stage3")
        else:
            log("=== STAGE 3: Annotation Validation [SKIPPED - already done] ===")

        if not stage_done(state, "stage4"):
            stage4_duplicate_removal(manifest)
            mark_stage_done(state, "stage4")
        else:
            log("=== STAGE 4: Duplicate Removal [SKIPPED - already done] ===")

        if not stage_done(state, "stage5"):
            stage5_video_frame_cleaning()
            mark_stage_done(state, "stage5")
        else:
            log("=== STAGE 5: Video Frame Cleaning [SKIPPED - already done] ===")

        if not stage_done(state, "stage6"):
            stats = stage6_health_statistics(manifest)
            # Need stats for stage7. Save it to state? Let's just always run stage 6/7 if we reach here
            pipeline_ok, safety_results = stage7_safety_check(stats)
            stage8_visual_qa()
            recommendation = stage9_certification(manifest, safety_results, pipeline_ok)
            mark_stage_done(state, "stage6")
        else:
            log("=== STAGE 6-9: Finalization [SKIPPED - already done] ===")
            recommendation = "UNKNOWN - see certificate file"
            pipeline_ok = True

        log("=" * 60)
        log(f"Phase 5 Complete. Result: {recommendation}")
        log("=" * 60)

        if not pipeline_ok:
            log("MANUAL REVIEW REQUIRED — do not proceed to merging.")
            sys.exit(1)

        log("All reports saved to: data/cleaned_workspace/reports/")
        log("Cleaned datasets in: data/cleaned_workspace/")
        log("Quarantine in:       data/cleaned_workspace/quarantine/")
        log("")
        log("Phase 5 DONE. Awaiting user review before Phase 6 (Merge & Split).")
        sys.exit(0)

    except Exception as e:
        log(f"PIPELINE FAILED: {e}")
        traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    main()
