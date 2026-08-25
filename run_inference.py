import os
import cv2
import json
import time
import numpy as np
from mmdet.apis import init_detector, inference_detector

def main():
    config_file = 'configs/custom_faster_rcnn_swin.py'
    checkpoint_file = 'work_dirs/master_dataset_baseline/best_coco_bbox_mAP_epoch_12.pth'
    video_path = 'drone flying video.mp4'
    output_video_path = 'output_video.mp4'
    json_path = 'detections.json'
    score_thr = 0.35
    
    print(f"Initializing model from {config_file}...")
    model = init_detector(config_file, checkpoint_file, device='cuda:0')
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30.0
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    print(f"Starting inference on {video_path} ({width}x{height} @ {fps}fps)...")
    
    frame_idx = 0
    total_detections = 0
    bird_count = 0
    drone_count = 0
    all_confs = []
    
    all_detections_log = []
    
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        result = inference_detector(model, frame)
        
        # In MMDetection 3.x, result is a DetDataSample
        pred_instances = result.pred_instances
        
        # Filter by score
        scores = pred_instances.scores.cpu().numpy()
        labels = pred_instances.labels.cpu().numpy()
        bboxes = pred_instances.bboxes.cpu().numpy()
        
        valid_idx = scores > score_thr
        valid_scores = scores[valid_idx]
        valid_labels = labels[valid_idx]
        valid_bboxes = bboxes[valid_idx]
        
        frame_dets = []
        for bbox, label, score in zip(valid_bboxes, valid_labels, valid_scores):
            x1, y1, x2, y2 = bbox
            class_name = model.dataset_meta['classes'][label]
            
            # draw
            color = (0, 255, 0) if class_name == 'Drone' else (0, 0, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"{class_name} {score:.2f}", (int(x1), int(y1)-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
            # stats
            total_detections += 1
            if class_name == 'Drone': drone_count += 1
            if class_name == 'Bird': bird_count += 1
            all_confs.append(float(score))
            
            frame_dets.append({
                'class': class_name,
                'score': float(score),
                'bbox': [float(x1), float(y1), float(x2), float(y2)]
            })
            
        all_detections_log.append({
            'frame': frame_idx,
            'detections': frame_dets
        })
        
        out.write(frame)
        frame_idx += 1
        
        if frame_idx % 50 == 0:
            print(f"Processed {frame_idx} frames...")
            
    end_time = time.time()
    
    cap.release()
    out.release()
    
    avg_fps = frame_idx / (end_time - start_time)
    avg_conf = np.mean(all_confs) if all_confs else 0.0
    
    with open(json_path, 'w') as f:
        json.dump(all_detections_log, f, indent=4)
        
    print("\n--- INFERENCE SUMMARY ---")
    print(f"Total Detections: {total_detections}")
    print(f"Bird Detections: {bird_count}")
    print(f"Drone Detections: {drone_count}")
    print(f"Average Confidence: {avg_conf:.4f}")
    print(f"Frames Processed: {frame_idx}")
    print(f"Processing FPS: {avg_fps:.2f}")

if __name__ == '__main__':
    main()
