import os
import ast
import re

def get_python_files(root_dir):
    py_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in {'.git', 'venv', 'env', '__pycache__', '.gemini'}]
        for f in filenames:
            if f.endswith('.py'):
                py_files.append(os.path.join(dirpath, f))
    return py_files

def extract_dependencies(py_file):
    imports = []
    file_refs = []
    
    try:
        with open(py_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Parse AST for imports
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for n in node.names:
                    imports.append(n.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
                    
        # Regex for common file extensions to catch configs, checkpoints, datasets
        ext_pattern = r'[\'"]([a-zA-Z0-9_./\\-]+\.(?:json|pth|py|yaml|yml|jpg|png|mp4|webp))[\'"]'
        matches = re.findall(ext_pattern, content)
        file_refs.extend(matches)
        
    except Exception as e:
        print(f"Failed to parse {py_file}: {e}")
        
    return imports, file_refs

def generate_dependency_graph(root_dir, output_file):
    print("Extracting dependencies...")
    py_files = get_python_files(root_dir)
    
    graph = {}
    for pf in py_files:
        imports, file_refs = extract_dependencies(pf)
        # Filter imports to only local project modules (naive approach)
        local_imports = [i for i in imports if not i.startswith(('os', 'sys', 'json', 're', 'time', 'cv2', 'torch', 'numpy', 'PIL', 'matplotlib', 'pycocotools', 'mmdet', 'sahi', 'ensemble_boxes'))]
        graph[pf] = {
            "imports": local_imports,
            "file_refs": file_refs
        }
        
    print("Generating DEPENDENCY_GRAPH.md...")
    with open(output_file, 'w') as f:
        f.write("# Phase 2: Dependency Analysis\n\n")
        
        f.write("## Local Imports per File\n")
        for pf, deps in graph.items():
            if deps["imports"]:
                f.write(f"- `{pf}` imports:\n")
                for i in set(deps["imports"]):
                    f.write(f"  - `{i}`\n")
                    
        f.write("\n## Hardcoded File References (Configs, Checkpoints, Datasets)\n")
        for pf, deps in graph.items():
            if deps["file_refs"]:
                f.write(f"- `{pf}` references:\n")
                for ref in set(deps["file_refs"]):
                    f.write(f"  - `{ref}`\n")
                    
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    generate_dependency_graph(".", "DEPENDENCY_GRAPH.md")
