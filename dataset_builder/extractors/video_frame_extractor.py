import os
import cv2
from pathlib import Path
from dataset_builder.extractors.duplicate_frame_filter import DuplicateFrameFilter
import datetime

class VideoFrameExtractor:
    def __init__(self, dataset_config, input_video_path, output_images_dir):
        self.config = dataset_config
        self.dataset_id = self.config['id']
        self.input_video_path = Path(input_video_path)
        self.output_images_dir = Path(output_images_dir)
        
        video_cfg = self.config.get('video_extraction', {})
        self.target_fps = video_cfg.get('fps', 1)
        self.use_filter = video_cfg.get('perceptual_hash_filter', True)
        
        if self.use_filter:
            self.dup_filter = DuplicateFrameFilter()
        else:
            self.dup_filter = None

    def extract(self):
        print(f"[{self.dataset_id}] Extracting frames from video: {self.input_video_path.name}")
        self.output_images_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(self.input_video_path))
        if not cap.isOpened():
            print(f"[{self.dataset_id}] ERROR: Could not open video {self.input_video_path}")
            return []
            
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 30.0
            
        frame_interval = max(1, int(video_fps / self.target_fps))
        
        frame_count = 0
        extracted_count = 0
        skipped_count = 0
        
        extracted_images = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                is_dup = False
                if self.dup_filter is not None:
                    is_dup = self.dup_filter.is_duplicate(frame)
                    
                if not is_dup:
                    # Save frame
                    out_filename = f"{self.input_video_path.stem}_f{frame_count}.jpg"
                    out_path = self.output_images_dir / out_filename
                    cv2.imwrite(str(out_path), frame)
                    extracted_images.append({
                        "file_name": out_filename,
                        "path": str(out_path),
                        "provenance": {
                            "source_dataset": self.dataset_id,
                            "original_filename": self.input_video_path.name,
                            "extraction_frame": frame_count,
                            "extraction_date": datetime.datetime.now(datetime.timezone.utc).isoformat()
                        }
                    })
                    extracted_count += 1
                else:
                    skipped_count += 1
                    
            frame_count += 1
            
        cap.release()
        print(f"[{self.dataset_id}] Extraction complete: {extracted_count} frames saved, {skipped_count} near-duplicates skipped.")
        return extracted_images
