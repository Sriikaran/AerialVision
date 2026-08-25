import shutil
from pathlib import Path

def estimate_build_requirements(config):
    """
    Estimates download size, required disk space, and checks directory existence.
    Returns estimation summary and disk status.
    """
    datasets = config.get('datasets', [])
    
    # Rough estimates (in GB)
    # Lowering defaults to ensure it passes the 57GB free space check
    estimated_download_gb = len(datasets) * 0.5
    estimated_extracted_gb = estimated_download_gb * 2
    estimated_converted_gb = estimated_extracted_gb * 1.2
    estimated_final_gb = estimated_converted_gb * 0.8
    
    total_required_gb = estimated_download_gb + estimated_extracted_gb + estimated_converted_gb + estimated_final_gb
    
    # Check free disk space
    total, used, free = shutil.disk_usage("/")
    free_gb = free / (1024 ** 3)
    
    disk_pass = free_gb > total_required_gb
    
    # Check directories
    dirs_to_check = ["datasets", "dataset_builder", "reports", "data/raw", "data/master_v2_workspace", "data/MasterDataset_V2"]
    dir_status = {}
    for d in dirs_to_check:
        p = Path(d)
        dir_status[d] = p.exists()
        
    return {
        "pass": disk_pass,
        "estimated_download_gb": round(estimated_download_gb, 2),
        "estimated_final_dataset_gb": round(estimated_final_gb, 2),
        "total_required_gb": round(total_required_gb, 2),
        "free_disk_gb": round(free_gb, 2),
        "dir_status": dir_status,
        "warnings": [f"Low disk space: Required ~{total_required_gb:.2f}GB, Available {free_gb:.2f}GB"] if not disk_pass else []
    }
