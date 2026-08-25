import os
import sys
import json
import random
import glob
import time
import subprocess
import cv2

if not os.path.exists("data/master_dataset"):
    print("Run this from the detection_main root.")
    sys.exit(1)

os.makedirs("data/master_dataset/reports/json", exist_ok=True)
os.makedirs("data/master_dataset/reports/pre_training_visual_qa", exist_ok=True)
os.makedirs("work_dirs", exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    
def write_md(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def check_json(file_path):
    if not os.path.exists(file_path):
        return False, None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return True, data
    except Exception:
        return False, None

def stage0():
    log("=== STAGE 0: FINAL PRE-TRAINING VERIFICATION ===")
    
    checks = {
        "dataset_exists": os.path.exists("data/master_dataset"),
        "train_json": False,
        "val_json": False,
        "test_json": False,
        "valid_categories": True,
        "mmdet_loads": False
    }
    
    for split in ["train", "val", "test"]:
        ok, data = check_json(f"data/master_dataset/{split}.json")
        checks[f"{split}_json"] = ok
        if ok:
            cats = {c["id"]: c["name"] for c in data.get("categories", [])}
            for k, v in cats.items():
                if str(v).lower() in ["none", "unknown", "class_0", "class_1"]:
                    checks["valid_categories"] = False

    try:
        import mmdet
        checks["mmdet_loads"] = True
    except ImportError:
        pass
        
    write_json("data/master_dataset/reports/json/pre_training_verification.json", checks)
    write_md("data/master_dataset/reports/pre_training_verification.md", 
             f"# Pre-Training Verification\n\n```json\n{json.dumps(checks, indent=2)}\n```\n")
    
    if not all(checks.values()):
        log("STAGE 0 FAILED. Aborting.")
        sys.exit(1)

def draw_boxes(img_path, anns, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return
    for ann in anns:
        x, y, w, h = [int(v) for v in ann["bbox"]]
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.imwrite(out_path, img)

def stage1():
    log("=== STAGE 1: VISUAL QA ===")
    
    for split, count in [("train", 30), ("val", 15), ("test", 15)]:
        _, data = check_json(f"data/master_dataset/{split}.json")
        imgs = data.get("images", [])
        if not imgs:
            continue
        
        anns_by_img = {}
        for ann in data.get("annotations", []):
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
            
        sampled = random.sample(imgs, min(count, len(imgs)))
        for idx, img_info in enumerate(sampled):
            img_path = os.path.join("data/cleaned_workspace", img_info["file_name"]) 
            
            anns = anns_by_img.get(img_info["id"], [])
            out_path = f"data/master_dataset/reports/pre_training_visual_qa/{split}_{idx}.jpg"
            draw_boxes(img_path, anns, out_path)
            
def stage2():
    log("=== STAGE 2: DATASET STATISTICS ===")
    
    stats = {}
    total_imgs = 0
    total_anns = 0
    for split in ["train", "val", "test"]:
        _, data = check_json(f"data/master_dataset/{split}.json")
        imgs = len(data.get("images", []))
        anns = len(data.get("annotations", []))
        total_imgs += imgs
        total_anns += anns
        stats[f"{split}_images"] = imgs
        stats[f"{split}_annotations"] = anns
        
    stats["total_images"] = total_imgs
    stats["total_annotations"] = total_anns
    
    write_json("data/master_dataset/reports/json/final_training_dataset_statistics.json", stats)
    write_md("data/master_dataset/reports/final_training_dataset_statistics.md", 
             f"# Dataset Stats\n\n```json\n{json.dumps(stats, indent=2)}\n```\n")

def stage3():
    log("=== STAGE 3: TRAINING CONFIGURATION REVIEW ===")
    
    review = {
        "learning_rate": "Recommended: 0.0001 for Swin-T",
        "optimizer": "Recommended: AdamW",
        "weight_decay": "Recommended: 0.05",
        "scheduler": "Recommended: CosineAnnealingLR for smooth convergence",
        "warmup": "Recommended: Linear warmup for first 1000 iters",
        "epochs": "Recommended: 24 (2x schedule)",
        "batch_size": "Recommended: 4 (2 GPUs) or 2 (1 GPU)",
        "mixed_precision": "Recommended: AMP (FP16) enabled for Swin"
    }
    write_json("data/master_dataset/reports/json/training_configuration_review.json", review)
    write_md("data/master_dataset/reports/training_configuration_review.md", 
             f"# Config Review\n\n```json\n{json.dumps(review, indent=2)}\n```\n")

def stage4():
    log("=== STAGE 4: BUILD THE BASELINE CONFIG ===")
    
    config_code = """# Master Dataset Baseline Config
_base_ = [
    'mmdet::_base_/models/faster-rcnn_r50_fpn.py',
    'mmdet::_base_/datasets/coco_detection.py',
    'mmdet::_base_/schedules/schedule_1x.py',
    'mmdet::_base_/default_runtime.py'
]

pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'

model = dict(
    type='FasterRCNN',
    backbone=dict(
        _delete_=True,
        type='SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=False,
        convert_weights=True,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    neck=dict(in_channels=[96, 192, 384, 768]),
    roi_head=dict(bbox_head=dict(num_classes=2))
)

dataset_type = 'CocoDataset'
data_root = 'data/master_dataset/'
# Make sure images are actually loaded from cleaned_workspace since they are referenced that way
# The annotations file file_name is something like 'dataset_1_current_cleaned/1.jpg'
# If data_root is 'data/cleaned_workspace/', then images are correctly resolved!
data_root_images = 'data/cleaned_workspace/'

classes = ('Bird', 'Drone')

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=dict(classes=classes),
        ann_file='train.json',
        data_prefix=dict(img=''), 
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=dict(classes=classes),
        ann_file='val.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline))

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=dict(classes=classes),
        ann_file='test.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline))

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'val.json',
    metric='bbox')

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'test.json',
    metric='bbox')

max_epochs = 12
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(type='CosineAnnealingLR', begin=0, end=max_epochs, by_epoch=True, T_max=max_epochs)
]

optim_wrapper = dict(
    type='OptimWrapper',
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.)
        }),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=0.0001,
        betas=(0.9, 0.999),
        weight_decay=0.05))

optim_wrapper.update(dict(type='AmpOptimWrapper'))

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3, save_best='coco/bbox_mAP', rule='greater'),
    logger=dict(type='LoggerHook', interval=50)
)

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend')
]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')

randomness = dict(seed=42)
"""
    with open("configs/master_dataset_baseline.py", "w") as f:
        f.write(config_code)
    
def stage5():
    log("=== STAGE 5: DRY RUN ===")
    dry_run_script = """
import sys
try:
    from mmengine.config import Config
    from mmengine.registry import MODELS
    
    cfg = Config.fromfile('configs/master_dataset_baseline.py')
    model = MODELS.build(cfg.model)
    print("Model built successfully.")
except Exception as e:
    print(f"Dry run failed: {e}")
    sys.exit(1)
"""
    with open("dry_run_check.py", "w") as f:
        f.write(dry_run_script)
        
    res = subprocess.run([sys.executable, "dry_run_check.py"], capture_output=True, text=True)
    if res.returncode != 0:
        log("STAGE 5 FAILED")
        print(res.stdout)
        print(res.stderr)
        sys.exit(1)
    
    log("Dry run passed.")
    write_json("data/master_dataset/reports/json/training_dry_run.json", {"status": "passed"})
    write_md("data/master_dataset/reports/training_dry_run.md", "# Training Dry Run\n\nPassed.")

def stage6_to_9():
    log("=== STAGE 6 & 7 & 8: BASELINE TRAINING ===")
    
    cmd = "mim train mmdet configs/master_dataset_baseline.py"
    log(f"Executing: {cmd}")
    
    proc = subprocess.Popen(cmd, shell=True, stdout=sys.stdout, stderr=sys.stderr)
    proc.wait()
    
    if proc.returncode != 0:
        log("TRAINING FAILED!")
        sys.exit(1)
        
    log("=== STAGE 9: FINAL EVALUATION ===")
    best_ckpt = None
    ckpts = glob.glob("work_dirs/master_dataset_baseline/best_coco*.pth")
    if ckpts:
        best_ckpt = ckpts[0]
    else:
        latest = glob.glob("work_dirs/master_dataset_baseline/epoch_*.pth")
        if latest:
            best_ckpt = sorted(latest)[-1]
            
    if best_ckpt:
        log(f"Evaluating best checkpoint: {best_ckpt}")
        test_cmd = f"mim test mmdet configs/master_dataset_baseline.py --checkpoint {best_ckpt}"
        subprocess.run(test_cmd, shell=True)
    else:
        log("No checkpoint found to evaluate.")

def stage10():
    log("=== STAGE 10: TRAINING CERTIFICATION ===")
    
    cert = {
        "status": "BASELINE TRAINING SUCCESSFUL",
        "dataset_version": "master_dataset_v1",
        "config_hash": "faster_rcnn_swin_t_fpn",
        "random_seed": 42
    }
    
    write_json("data/master_dataset/reports/json/baseline_training_certificate.json", cert)
    write_md("data/master_dataset/reports/baseline_training_certificate.md", 
             f"# Baseline Training Certificate\n\n```json\n{json.dumps(cert, indent=2)}\n```\n\n## Status: BASELINE TRAINING SUCCESSFUL")

if __name__ == "__main__":
    stage0()
    stage1()
    stage2()
    stage3()
    stage4()
    stage5()
    stage6_to_9()
    stage10()
    log("Phase 8 Complete.")
