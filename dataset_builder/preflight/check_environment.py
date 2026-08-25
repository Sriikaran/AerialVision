import sys
import platform
import psutil
import os

def run_environment_check():
    """
    Validates Python version, OS, available RAM, virtual environment status, and CUDA availability.
    """
    env_status = {
        "python_version": sys.version.split(' ')[0],
        "os": platform.system() + " " + platform.release(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
        "in_venv": hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix),
        "cuda_available": False,
        "cuda_device_name": None,
        "pass": True,
        "warnings": []
    }
    
    try:
        import torch
        env_status["cuda_available"] = torch.cuda.is_available()
        if env_status["cuda_available"]:
            env_status["cuda_device_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        env_status["warnings"].append("PyTorch is not installed. CUDA availability could not be verified.")
        
    if not env_status["in_venv"]:
        env_status["warnings"].append("Not running inside a virtual environment. This is highly recommended.")
        
    if env_status["available_ram_gb"] < 4.0:
        env_status["warnings"].append("Less than 4GB of RAM available. Large datasets might cause out-of-memory errors during merge/split.")
        
    # We won't fail the preflight for environment issues unless absolutely catastrophic
    if sys.version_info < (3, 8):
        env_status["warnings"].append(f"Python 3.8+ recommended. You have {env_status['python_version']}.")
        
    return env_status
