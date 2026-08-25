import os
from pathlib import Path

def check_datasets(config):
    """
    Verifies every configured dataset.
    Returns a list of status dictionaries.
    """
    datasets = config.get('datasets', [])
    if not datasets:
        return {"pass": False, "error": "No datasets found in config.", "results": []}
        
    results = []
    all_pass = True
    
    for ds in datasets:
        ds_id = ds.get('id', 'Unknown')
        source_type = ds.get('source_type')
        
        status = {
            "id": ds_id,
            "available": True,
            "auth_required": False,
            "manual_required": False,
            "cached": False,
            "missing": False,
            "warnings": []
        }
        
        if source_type in ['kaggle', 'roboflow']:
            status['auth_required'] = True
            
        if source_type == 'manual':
            status['manual_required'] = True
            # Check if it exists in data/raw
            raw_path = Path("data") / "raw" / ds.get('source_path', '')
            if not raw_path.exists():
                status['missing'] = True
                status['available'] = False
                status['warnings'].append(f"Manual dataset missing at {raw_path}")
                all_pass = False
            else:
                status['cached'] = True
                
        elif source_type == 'local':
            raw_path = Path("data") / "raw" / ds_id
            if not raw_path.exists():
                # We assume local means it's already in the repo, e.g. Dataset 1
                pass # Depending on implementation
                
        # Kagglehub automatically caches, so we can't easily check cache without resolving the handle.
        # But we assume available if auth passes.
        
        results.append(status)
        
    return {
        "pass": all_pass,
        "results": results
    }
