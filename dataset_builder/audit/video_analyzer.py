import os
import json
import cv2
from pathlib import Path
from typing import Dict, Any, Tuple
from .performance_logger import track_performance

@track_performance("video_analyzer")
def analyze_videos(config: Dict[str, Any], raw_dir_base: str = "data/raw", reports_dir: str = "data/reports") -> Tuple[Dict[str, Any], int]:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    md_file = reports_path / "video_analysis.md"
    json_file = reports_path / "json" / "video_analysis.json"
    
    datasets = config.get('datasets', [])
    results = {}
    total_files = 0
    
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Video Analysis Report\n\n")
        f.write("| Dataset | Video Count | Total Duration (s) | Avg FPS | Avg Resolution |\n")
        f.write("|---|---|---|---|---|\n")
        
        for ds in datasets:
            if not ds.get('enabled', True) or ds.get('format') != 'video':
                continue
                
            ds_id = ds['id']
            raw_dir = Path(raw_dir_base) / ds_id
            
            if ds.get('source_type') == 'manual' and not raw_dir.exists():
                raw_dir = Path(ds.get('path', str(raw_dir)))
                
            video_cnt = 0
            total_dur = 0.0
            fps_list = []
            widths, heights = [], []
            
            if raw_dir.exists():
                for root, _, files in os.walk(raw_dir):
                    total_files += len(files)
                    for file in files:
                        ext = Path(file).suffix.lower()
                        if ext in ['.mp4', '.avi', '.mov']:
                            try:
                                path = os.path.join(root, file)
                                cap = cv2.VideoCapture(path)
                                if cap.isOpened():
                                    video_cnt += 1
                                    fps = cap.get(cv2.CAP_PROP_FPS)
                                    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                                    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                                    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                                    
                                    if fps > 0:
                                        total_dur += frame_count / fps
                                        fps_list.append(fps)
                                        widths.append(w)
                                        heights.append(h)
                                cap.release()
                            except Exception: pass
                            
            avg_fps = sum(fps_list)/len(fps_list) if fps_list else 0
            avg_w = int(sum(widths)/len(widths)) if widths else 0
            avg_h = int(sum(heights)/len(heights)) if heights else 0
            
            results[ds_id] = {
                "video_count": video_cnt,
                "total_duration_s": round(total_dur, 2),
                "avg_fps": round(avg_fps, 2),
                "avg_resolution": [avg_w, avg_h]
            }
            f.write(f"| {ds_id} | {video_cnt} | {total_dur:.1f} | {avg_fps:.1f} | {avg_w}x{avg_h} |\n")
            
    with open(json_file, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=4)
        
    return results, total_files
