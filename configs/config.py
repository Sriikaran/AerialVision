import yaml

def load_config(config_path):
    """
    Load configuration from a YAML file.
    
    Args:
        config_path (str): Path to the yaml config file.
        
    Returns:
        dict: Configuration dictionary.
    """
    # Placeholder for actual yaml loading
    # with open(config_path, 'r') as f:
    #     config = yaml.safe_load(f)
    # return config
    
    # Returning a dummy config for now
    return {
        "sr_enabled": True,
        "detector_model": "yolov8n",
        "tracker_type": "byte_track"
    }
