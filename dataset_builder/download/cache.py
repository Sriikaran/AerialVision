from pathlib import Path

class CacheManager:
    """Manages cache detection to skip downloads if datasets already exist."""
    
    def __init__(self, raw_dir="data/raw"):
        self.raw_dir = Path(raw_dir)
        
    def check_cache(self, dataset_id, expected_archive=None):
        """
        Returns a tuple: (is_cached, is_extracted, cached_path)
        """
        ds_dir = self.raw_dir / dataset_id
        
        # Check if fully extracted and has contents
        is_extracted = False
        if ds_dir.exists() and ds_dir.is_dir():
            if any(ds_dir.iterdir()):
                is_extracted = True
                
        # Check for archive
        has_archive = False
        archive_path = None
        if expected_archive:
            archive_path = self.raw_dir / expected_archive
            if archive_path.exists() and archive_path.stat().st_size > 0:
                has_archive = True
                
        is_cached = is_extracted or has_archive
        
        return is_cached, is_extracted, archive_path if has_archive else (ds_dir if is_extracted else None)
