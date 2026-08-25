import os
import json
import time
import psutil
import hashlib
import traceback
import shutil
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from dataset_builder.converters.validator import CocoValidator
from dataset_builder.converters.visual_qa import VisualQA

class BaseConverter(ABC):
    def __init__(self, dataset_config, input_dir, output_dir, reports_dir="data/reports"):
        self.config = dataset_config
        self.dataset_id = self.config['id']
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.reports_dir = Path(reports_dir)
        
        # Ensure directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        (self.reports_dir / "json").mkdir(parents=True, exist_ok=True)
        
        self.start_time = None
        self.end_time = None
        
        self.log = {
            "dataset_id": self.dataset_id,
            "success": False,
            "warnings": [],
            "skipped_images": 0,
            "skipped_annotations": 0,
            "failed_files": [],
            "corrections": [],
            "orphan_images": [],
            "orphan_annotations": []
        }
        
    def _create_base_coco(self):
        return {
            "info": {
                "description": f"Converted from {self.dataset_id}",
                "version": "1.0",
                "year": datetime.now().year,
                "date_created": datetime.now().isoformat(),
                "converter_version": "2.0" # Phase 4 robust converter
            },
            "licenses": [{"id": 1, "name": "Unknown"}],
            "images": [],
            "annotations": [],
            "categories": []
        }
        
    def log_warning(self, msg):
        self.log["warnings"].append(msg)
        print(f"[{self.dataset_id}] WARNING: {msg}")
        
    def log_correction(self, msg):
        self.log["corrections"].append(msg)
        
    def compute_fingerprint(self, json_path):
        with open(json_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        
        with open(json_path, 'r', encoding='utf-8') as f:
            coco = json.load(f)
            
        return {
            "sha256": file_hash,
            "image_count": len(coco.get('images', [])),
            "annotation_count": len(coco.get('annotations', [])),
            "category_count": len(coco.get('categories', []))
        }

    def isolate_failure(self, error):
        failed_dir = self.output_dir.parent / "failed_conversions" / self.dataset_id
        failed_dir.mkdir(parents=True, exist_ok=True)
        
        tb = traceback.format_exc()
        with open(failed_dir / "stack_trace.txt", "w") as f:
            f.write(tb)
            
        print(f"[{self.dataset_id}] FAILED. Isolated to {failed_dir}")
        self.log["success"] = False
        self.log["error"] = str(error)

    def execute(self):
        self.start_time = time.time()
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss
        
        try:
            print(f"[{self.dataset_id}] Starting conversion...")
            output_json = self.convert()
            
            # Validation
            print(f"[{self.dataset_id}] Validating COCO format...")
            validator = CocoValidator(output_json, self.input_dir, self.log)
            validator.validate()
            
            # Visual QA
            print(f"[{self.dataset_id}] Generating Visual QA...")
            qa = VisualQA(output_json, self.input_dir, self.reports_dir / "conversion_visual_qa" / self.dataset_id)
            qa.generate()
            
            # Fingerprint
            fingerprint = self.compute_fingerprint(output_json)
            
            self.log["success"] = True
            
        except Exception as e:
            self.isolate_failure(e)
            fingerprint = None
            output_json = None
            
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        mem_after = process.memory_info().rss
        
        # Save log
        self.log["start_time"] = self.start_time
        self.log["end_time"] = self.end_time
        self.log["duration"] = duration
        self.log["peak_ram_mb"] = (mem_after - mem_before) / (1024 * 1024)
        
        log_file = self.reports_dir / "json" / f"{self.dataset_id}_conversion_log.json"
        with open(log_file, "w") as f:
            json.dump(self.log, f, indent=4)
            
        return output_json, fingerprint, self.log

    @abstractmethod
    def convert(self) -> Path:
        """
        Converts the dataset to COCO format, saves it to self.output_dir / 'annotations.json'.
        Returns the Path to the saved JSON.
        """
        pass
