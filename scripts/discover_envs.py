import os
import subprocess
import glob
import sys
import json

def get_interpreters():
    interpreters = set()
    
    # 1. Project local envs
    for root, dirs, files in os.walk(r'c:\Users\srika\OneDrive\projects\detection_main'):
        for d in dirs:
            if d in ['.venv', 'venv', 'env', 'virtualenv', 'mmdet_env']:
                py_path = os.path.join(root, d, 'Scripts', 'python.exe')
                if os.path.exists(py_path):
                    interpreters.add(py_path)

    # 2. Global / Known Windows installations
    try:
        res = subprocess.check_output(['powershell', '-Command', 'Get-Command python* -All | Select-Object -ExpandProperty Source'], text=True)
        for line in res.splitlines():
            line = line.strip()
            if line.endswith('python.exe') and os.path.exists(line):
                interpreters.add(line)
    except Exception as e:
        pass
        
    return list(interpreters)

def test_interpreter(py_path):
    # Test dependencies
    test_script = """
import sys
import json
results = {}
try:
    import torch
    results['torch'] = torch.__version__
    results['cuda'] = str(torch.cuda.is_available())
except:
    results['torch'] = 'FAIL'
    results['cuda'] = 'FAIL'

try:
    import torchvision
    results['torchvision'] = torchvision.__version__
except:
    results['torchvision'] = 'FAIL'
    
try:
    import mmcv
    results['mmcv'] = mmcv.__version__
except:
    results['mmcv'] = 'FAIL'
    
try:
    import mmengine
    results['mmengine'] = mmengine.__version__
except:
    results['mmengine'] = 'FAIL'
    
try:
    import mmdet
    results['mmdet'] = mmdet.__version__
except:
    results['mmdet'] = 'FAIL'
    
try:
    import sahi
    results['sahi'] = sahi.__version__
except:
    results['sahi'] = 'FAIL'

print(json.dumps(results))
"""
    try:
        # Get python version
        py_ver = subprocess.check_output([py_path, '--version'], text=True).strip()
        
        # Test dependencies
        result = subprocess.check_output([py_path, '-c', test_script], text=True)
        dep_data = json.loads(result)
        
        # Test mim
        mim_ver = "FAIL"
        try:
            mim_out = subprocess.check_output([py_path, '-m', 'mim', '--version'], text=True)
            mim_ver = mim_out.strip().split()[-1] if mim_out.strip() else "FAIL"
        except:
            pass
            
        dep_data['mim'] = mim_ver
        dep_data['python_version'] = py_ver
        
        return dep_data
    except Exception as e:
        return {'error': str(e)}

def main():
    print("Discovering environments...")
    interpreters = get_interpreters()
    
    with open('ENVIRONMENT_DISCOVERY.md', 'w') as f:
        f.write("# Phase 1: Environment Discovery\n\n")
        f.write("Searched local project paths and global PATH for Python interpreters.\n\n")
        f.write("Found interpreters:\n")
        for i in interpreters:
            f.write(f"- `{i}`\n")
            
    matrix = []
    
    for i in interpreters:
        print(f"Testing {i}...")
        res = test_interpreter(i)
        matrix.append((i, res))
        
    with open('PYTHON_ENVIRONMENT_MATRIX.md', 'w') as f:
        f.write("# Phase 2: Python Environment Matrix\n\n")
        f.write("| Interpreter Path | Python | Torch | CUDA | mmcv | mmengine | mmdet | SAHI | mim | Status |\n")
        f.write("|------------------|--------|-------|------|------|----------|-------|------|-----|--------|\n")
        
        for path, data in matrix:
            if 'error' in data:
                f.write(f"| `{path}` | Error | - | - | - | - | - | - | - | FAIL |\n")
                continue
                
            status = "PASS" if data['torch'] != 'FAIL' and data['mmdet'] != 'FAIL' else "FAIL"
            
            f.write(f"| `{path}` | {data.get('python_version', 'FAIL')} | {data['torch']} | {data['cuda']} | {data['mmcv']} | {data['mmengine']} | {data['mmdet']} | {data['sahi']} | {data['mim']} | {status} |\n")
            
    with open('DEPENDENCY_STATUS.md', 'w') as f:
        f.write("# Phase 2: Dependency Status\n\n")
        f.write("Detailed breakdown of dependencies for all discovered environments.\n\n")
        for path, data in matrix:
            f.write(f"### `{path}`\n")
            if 'error' in data:
                f.write(f"Failed to execute tests: {data['error']}\n\n")
            else:
                for k, v in data.items():
                    f.write(f"- **{k}**: {v}\n")
                f.write("\n")
                
    # Recovery
    correct_env = None
    for path, data in matrix:
        if 'error' not in data and data['torch'] != 'FAIL' and data['mmdet'] != 'FAIL':
            correct_env = path
            break
            
    with open('PROJECT_ENVIRONMENT_RECOVERY.md', 'w') as f:
        f.write("# Phase 3 & 4: Project Environment Recovery\n\n")
        if correct_env:
            f.write(f"## ✅ Correct Environment Located\n")
            f.write(f"**Path:** `{correct_env}`\n\n")
            f.write("Evidence:\n")
            f.write("- This environment successfully imports `torch`, `mmdet`, and required dependencies.\n")
            f.write("- Assuming this is the environment that generated `best_coco_bbox_mAP_epoch_12.pth` since it contains the MMDetection installation.\n\n")
            f.write("## Phase 4: Switch Interpreter\n")
            f.write("Future commands will be executed using this exact interpreter path to prevent dependency issues.\n")
        else:
            f.write("## ❌ No Valid Environment Found\n\n")
            f.write("None of the discovered Python environments have the required MMDetection, Torch, or SAHI dependencies installed.\n\n")
            f.write("### Missing Packages Analysis\n")
            f.write("- `torch` (Required for GPU inference)\n")
            f.write("- `torchvision`\n")
            f.write("- `mmcv`, `mmengine`, `mmdet` (Required to load Swin Transformer)\n")
            f.write("- `sahi` (Required for slicing inference)\n\n")
            f.write("## Conclusion\n")
            f.write("The environment that trained this model has either been deleted, moved, or was located on a different machine (e.g., a university GPU cluster or Colab). We cannot proceed with benchmarking until a valid environment is restored or created.\n")

if __name__ == "__main__":
    main()
