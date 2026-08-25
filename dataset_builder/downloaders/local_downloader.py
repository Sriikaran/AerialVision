import os
from pathlib import Path
from dataset_builder.downloaders.base import BaseDownloader

class LocalDownloader(BaseDownloader):
    def download(self):
        source_path = Path(self.config['path'])
        if not source_path.exists():
            print(f"[{self.dataset_id}] ERROR: Local dataset '{self.dataset_id}' not found at {source_path}.")
            print(f"[{self.dataset_id}] The pipeline will skip this dataset and continue.")
            return None
            
        print(f"[{self.dataset_id}] Local dataset verified at {source_path}.")
        return source_path
