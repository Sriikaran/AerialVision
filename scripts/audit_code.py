import os
import re

def get_python_files(root_dir):
    py_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in {'.git', 'venv', 'env', '__pycache__', '.gemini'}]
        for f in filenames:
            if f.endswith('.py'):
                py_files.append(os.path.join(dirpath, f))
    return py_files

def audit_code(root_dir, output_file):
    print("Auditing code...")
    py_files = get_python_files(root_dir)
    
    issues = {}
    
    for pf in py_files:
        try:
            with open(pf, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            file_issues = []
            for i, line in enumerate(lines):
                # Check TODO/FIXME
                if re.search(r'#.*(?:TODO|FIXME)', line, re.IGNORECASE):
                    file_issues.append(f"Line {i+1}: Found TODO/FIXME - {line.strip()}")
                
                # Check debug prints
                if re.search(r'^\s*print\(', line) and not pf.endswith(('benchmark_search.py', 'audit_project.py', 'audit_dependencies.py', 'audit_code.py')):
                    file_issues.append(f"Line {i+1}: Possible debug print - {line.strip()}")
                    
                # Check commented out code (naive check)
                if re.search(r'^\s*#\s*(?:def|class|if|for|while|import|from)\s', line):
                    file_issues.append(f"Line {i+1}: Commented out code - {line.strip()}")
                    
            if file_issues:
                issues[pf] = file_issues
        except Exception as e:
            print(f"Failed {pf}: {e}")
            
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# Phase 5: Code Cleanup Report\n\n")
        if not issues:
            f.write("No major issues found in codebase.\n")
        for pf, file_issues in issues.items():
            f.write(f"## `{pf}`\n")
            for iss in file_issues:
                f.write(f"- {iss}\n")
            f.write("\n")
            
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    audit_code(".", "CODE_CLEANUP_REPORT.md")
