from pycocotools.coco import COCO
import sys

def validate_coco_format(coco_json_path):
    """
    Validates COCO JSON schema by loading it through pycocotools.
    Returns True if valid, False otherwise.
    """
    try:
        # Suppress standard output from pycocotools loading
        import io
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            coco = COCO(coco_json_path)
            
        if len(coco.imgs) == 0:
            print(f"[Validation WARNING] COCO dataset at {coco_json_path} has 0 images.")
            return False
            
        print(f"[Validation] COCO JSON at {coco_json_path} is valid.")
        return True
    except Exception as e:
        print(f"[Validation ERROR] COCO validation failed for {coco_json_path}: {e}")
        return False
