import os
import json
from pathlib import Path

class ConversionError(Exception):
    pass

class CocoValidator:
    def __init__(self, coco_path, raw_input_dir, log):
        self.coco_path = Path(coco_path)
        self.raw_input_dir = Path(raw_input_dir)
        self.log = log
        self.coco = None

    def validate(self):
        with open(self.coco_path, 'r', encoding='utf-8') as f:
            self.coco = json.load(f)

        self._check_schema()
        self._check_unique_ids()
        self._check_consistency()
        self._check_bboxes()

    def _check_schema(self):
        required_keys = ['images', 'annotations', 'categories']
        for k in required_keys:
            if k not in self.coco:
                raise ConversionError(f"Missing required key '{k}' in COCO output.")

    def _check_unique_ids(self):
        img_ids = [img['id'] for img in self.coco['images']]
        if len(img_ids) != len(set(img_ids)):
            raise ConversionError("Duplicate image IDs found.")

        ann_ids = [ann['id'] for ann in self.coco['annotations']]
        if len(ann_ids) != len(set(ann_ids)):
            raise ConversionError("Duplicate annotation IDs found.")

    def _check_consistency(self):
        img_ids = set([img['id'] for img in self.coco['images']])
        cat_ids = set([cat['id'] for cat in self.coco['categories']])
        
        orphan_annotations = []
        for ann in self.coco['annotations']:
            if ann['image_id'] not in img_ids:
                orphan_annotations.append(ann['id'])
                self.log["warnings"].append(f"Annotation {ann['id']} references missing image {ann['image_id']}")
            if ann['category_id'] not in cat_ids:
                raise ConversionError(f"Annotation {ann['id']} references missing category {ann['category_id']}")
                
        self.log["orphan_annotations"] = orphan_annotations

    def _check_bboxes(self):
        # Validate coordinates
        for ann in self.coco['annotations']:
            if 'bbox' in ann:
                x, y, w, h = ann['bbox']
                if w <= 0 or h <= 0:
                    raise ConversionError(f"Invalid bbox dimensions in annotation {ann['id']}: w={w}, h={h}")
                # COCO bboxes should be absolute pixels. If they are all < 1, it might be un-denormalized.
                if 0 < x < 1 and 0 < y < 1 and 0 < w < 1 and 0 < h < 1:
                    self.log["warnings"].append(f"Annotation {ann['id']} bbox coordinates appear normalized (all < 1).")
