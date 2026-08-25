import argparse
import time
import json
import hashlib
from pathlib import Path

import cv2
import mmcv
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector
from mmdet.registry import VISUALIZERS
from mmcv.transforms import Compose

def get_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--out', type=str, default='outputs/video_inference/our_video_inference.mp4')
    parser.add_argument('--score-thr', type=float, default=0.35)
    args = parser.parse_args()

    # Stage 1: Prove production checkpoint is loaded
    cfg_path = Path(args.config).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    
    print("\n--- CRITICAL VERIFICATION: STAGE 1 ---")
    print(f"Absolute Config Path: {cfg_path}")
    print(f"Absolute Checkpoint Path: {ckpt_path}")
    
    if not ckpt_path.exists():
        print("ERROR: Checkpoint not found. Aborting.")
        return
        
    ckpt_hash = get_sha256(ckpt_path)
    print(f"Checkpoint SHA256: {ckpt_hash}")

    print("\nInitializing model...")
    model = init_detector(str(cfg_path), str(ckpt_path), device='cuda:0')
    
    cfg = Config.fromfile(str(cfg_path))
    
    classes_from_model = model.dataset_meta.get('classes', [])
    print(f"Classes from Model Meta: {classes_from_model}")
    
    print("Model initialized successfully. Real inference is ACTIVE.\n")

    # Set up pipeline
    model.cfg.test_dataloader.dataset.pipeline[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
    
    # Init visualizer
    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta

    video_reader = mmcv.VideoReader(args.video)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    video_writer = cv2.VideoWriter(
        str(out_path), fourcc, video_reader.fps,
        (video_reader.width, video_reader.height))

    raw_predictions = []
    filtered_predictions = []
    
    print(f"Processing {len(video_reader)} frames...")
    
    for frame_id, frame in enumerate(video_reader):
        result = inference_detector(model, frame, test_pipeline=test_pipeline)
        
        # Stage 2: Save BOTH raw and final predictions
        if frame_id < 100:
            pred_instances = result.pred_instances
            bboxes = pred_instances.bboxes.cpu().numpy().tolist()
            scores = pred_instances.scores.cpu().numpy().tolist()
            labels = pred_instances.labels.cpu().numpy().tolist()
            
            for bbox, score, label in zip(bboxes, scores, labels):
                raw_predictions.append({
                    'frame_id': frame_id,
                    'bbox': bbox,
                    'score': score,
                    'label': classes_from_model[label] if label < len(classes_from_model) else label
                })
                
                if score >= args.score_thr:
                    filtered_predictions.append({
                        'frame_id': frame_id,
                        'bbox': bbox,
                        'score': score,
                        'label': classes_from_model[label] if label < len(classes_from_model) else label
                    })

        # Render output
        visualizer.add_datasample(
            name='video',
            image=frame,
            data_sample=result,
            draw_gt=False,
            show=False,
            pred_score_thr=args.score_thr)
            
        rendered_frame = visualizer.get_image()
        video_writer.write(rendered_frame)
        
        if frame_id % 10 == 0:
            print(f"Processed frame {frame_id}/{len(video_reader)}")
            
        if frame_id >= 10:
            break

    video_writer.release()
    
    debug_dir = Path("outputs/debug")
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    with open(debug_dir / "raw_predictions.json", "w") as f:
        json.dump(raw_predictions, f, indent=2)
        
    with open(debug_dir / "filtered_predictions.json", "w") as f:
        json.dump(filtered_predictions, f, indent=2)

    print(f"\nInference complete! Output saved to {out_path}")
    print(f"Raw predictions saved to {debug_dir / 'raw_predictions.json'}")

if __name__ == "__main__":
    main()
