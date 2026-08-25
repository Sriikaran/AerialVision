from dataset_builder.converters.yolo_to_coco import YoloToCocoConverter
from dataset_builder.converters.voc_to_coco import VocToCocoConverter
from dataset_builder.converters.coco_normalizer import normalize_coco

def get_converter(dataset_config, input_dir, output_dir):
    format_type = dataset_config.get('format')
    if format_type == 'yolo':
        return YoloToCocoConverter(dataset_config, input_dir, output_dir)
    elif format_type == 'voc':
        return VocToCocoConverter(dataset_config, input_dir, output_dir)
    elif format_type == 'coco':
        # If it's already COCO, we just pass through to normalization
        class PassthroughConverter:
            def __init__(self, ds_id, i, o):
                self.id = ds_id
                self.i = i
                self.o = o
            def convert(self):
                print(f"[{self.id}] Format is COCO, skipping conversion.")
                # We expect annotations.json to exist in self.i
                return self.i / "annotations.json"
        return PassthroughConverter(dataset_config['id'], input_dir, output_dir)
    elif format_type == 'video':
        from dataset_builder.converters.video_converter import VideoConverter
        return VideoConverter(dataset_config, input_dir, output_dir)
    else:
        raise ValueError(f"Unknown format '{format_type}' for dataset '{dataset_config['id']}'")
