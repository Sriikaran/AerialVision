import importlib

def run_dependencies_check():
    """
    Checks for critical and optional dependencies.
    Build fails if a critical dependency is missing.
    """
    critical_deps = [
        ("cv2", "opencv-python"),
        ("pycocotools", "pycocotools"),
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("kagglehub", "kagglehub"),
        ("kaggle", "kaggle"),
        ("roboflow", "roboflow"),
        ("requests", "requests"),
        ("tqdm", "tqdm"),
        ("skimage", "scikit-image"),
        ("imagehash", "imagehash"),
        ("yaml", "pyyaml"),
        ("dotenv", "python-dotenv"),
        ("psutil", "psutil")
    ]
    
    optional_deps = [
        ("mmdet", "mmdetection"),
        ("mmengine", "mmengine"),
        ("mmcv", "mmcv"),
        ("torch", "torch")
    ]
    
    missing_critical = []
    for module_name, pip_name in critical_deps:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing_critical.append(pip_name)
            
    missing_optional = []
    for module_name, pip_name in optional_deps:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing_optional.append(pip_name)
            
    status = {
        "pass": len(missing_critical) == 0,
        "missing_critical": missing_critical,
        "missing_optional": missing_optional,
        "install_command": f"pip install {' '.join(missing_critical)}" if missing_critical else None
    }
    
    return status
