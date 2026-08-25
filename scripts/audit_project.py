import os
import hashlib
from collections import defaultdict

def get_file_hash(filepath):
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as afile:
            buf = afile.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = afile.read(65536)
    except:
        return None
    return hasher.hexdigest()

def format_size(size):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"

def generate_audit(root_dir, output_file):
    print("Scanning project...")
    file_sizes = []
    dir_sizes = defaultdict(int)
    file_hashes = defaultdict(list)
    total_files = 0
    total_size = 0
    
    # Exclude virtual environments, git, and artifacts to avoid blowing up
    exclude_dirs = {'.git', 'venv', 'env', '.env', '__pycache__', '.gemini'}
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Modify dirnames in-place to exclude directories
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        
        dir_size = 0
        for f in filenames:
            filepath = os.path.join(dirpath, f)
            try:
                size = os.path.getsize(filepath)
            except OSError:
                continue
                
            file_sizes.append((filepath, size))
            dir_size += size
            total_size += size
            total_files += 1
            
            # Hash files (only if > 0 bytes and < 100MB to save time)
            if 0 < size < 100 * 1024 * 1024:
                h = get_file_hash(filepath)
                if h:
                    file_hashes[h].append(filepath)
                    
        # Accumulate size to parent directories
        parts = dirpath.split(os.sep)
        for i in range(1, len(parts) + 1):
            parent = os.sep.join(parts[:i])
            dir_sizes[parent] += dir_size
            
    print("Generating report...")
    file_sizes.sort(key=lambda x: x[1], reverse=True)
    sorted_dirs = sorted(dir_sizes.items(), key=lambda x: x[1], reverse=True)
    
    duplicates = {h: paths for h, paths in file_hashes.items() if len(paths) > 1}
    
    with open(output_file, 'w') as f:
        f.write("# Phase 1: Project Forensic Audit\n\n")
        f.write(f"- **Total Files**: {total_files}\n")
        f.write(f"- **Total Size**: {format_size(total_size)}\n\n")
        
        f.write("## Largest Files (Top 20)\n")
        for filepath, size in file_sizes[:20]:
            f.write(f"- `{filepath}`: {format_size(size)}\n")
            
        f.write("\n## Largest Directories (Top 20)\n")
        for dirpath, size in sorted_dirs[:20]:
            f.write(f"- `{dirpath}`: {format_size(size)}\n")
            
        f.write("\n## Duplicate Files (Potential Redundancy)\n")
        dup_count = 0
        for h, paths in duplicates.items():
            if dup_count > 50:
                f.write("- ... and more.\n")
                break
            # Ignore empty or tiny duplicates like __init__.py
            if os.path.getsize(paths[0]) > 1024: 
                f.write(f"- Hash `{h}` ({format_size(os.path.getsize(paths[0]))}):\n")
                for p in paths:
                    f.write(f"  - `{p}`\n")
                dup_count += 1
                
    print(f"Report saved to {output_file}")

if __name__ == "__main__":
    generate_audit(".", "PROJECT_AUDIT.md")
