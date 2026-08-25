import os
import cv2
import json
from pathlib import Path
from dataset_builder.converters.base import BaseConverter

class VideoConverter(BaseConverter):
    def convert(self):
        output_json = self.output_dir / "annotations.json"
        coco = self._create_base_coco()
        
        # We don't have categories in raw videos, but we can infer from config if we want
        if self.config.get('categories'):
            for i, c in enumerate(self.config['categories']):
                coco['categories'].append({"id": i, "name": c, "supercategory": "none"})
                
        # Get target FPS from config
        target_fps = 2
        if 'video_extraction' in self.config and 'fps' in self.config['video_extraction']:
            target_fps = self.config['video_extraction']['fps']
            
        videos = []
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    videos.append(Path(root) / file)
                    
        img_id_counter = 1
        
        for video_path in videos:
            cap = cv2.VideoCapture(str(video_path))
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            
            if native_fps <= 0:
                self.log_warning(f"Could not read FPS for {video_path}, skipping.")
                cap.release()
                continue
                
            frame_interval = int(round(native_fps / target_fps))
            if frame_interval < 1: frame_interval = 1
            
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                if frame_idx % frame_interval == 0:
                    img_name = f"{video_path.stem}_frame_{frame_idx:06d}.jpg"
                    out_img_path = self.output_dir / img_name
                    cv2.imwrite(str(out_img_path), frame)
                    
                    h_img, w_img, _ = frame.shape
                    
                    coco['images'].append({
                        "id": img_id_counter,
                        "file_name": img_name,
                        "width": w_img,
                        "height": h_img,
                        "original_image_name": str(video_path.name),
                        "source_dataset": self.dataset_id
                    })
                    img_id_counter += 1
                    
                frame_idx += 1
                
            cap.release()
            
        with open(output_json, 'w') as f:
            json.dump(coco, f)
            
        return output_json
