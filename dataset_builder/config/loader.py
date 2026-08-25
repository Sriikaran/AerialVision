import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

def load_config(config_path="dataset_builder/config/datasets.yaml"):
    """Loads the datasets configuration YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.absolute()}")
    
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def validate_environment():
    """
    Loads environment variables from .env if present.
    Credentials validation is now deferred to the Preflight Stage (Stage 0).
    """
    load_dotenv(override=False)

if __name__ == "__main__":
    validate_environment()
    cfg = load_config()
    print("Configuration loaded successfully. Datasets:")
    for ds in cfg.get('datasets', []):
        print(f" - {ds['id']} (Source: {ds['source_type']})")
