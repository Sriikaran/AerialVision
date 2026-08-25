import hashlib
from pathlib import Path

def verify_checksum(file_path, expected_hash, algorithm='md5'):
    """
    Verifies the checksum of a downloaded file.
    Returns True if valid, False if invalid.
    """
    p = Path(file_path)
    if not p.exists():
        return False
        
    hash_func = getattr(hashlib, algorithm)()
    with open(p, "rb") as f:
        # Read in chunks for memory efficiency
        for chunk in iter(lambda: f.read(4096), b""):
            hash_func.update(chunk)
            
    file_hash = hash_func.hexdigest()
    return file_hash.lower() == expected_hash.lower()
