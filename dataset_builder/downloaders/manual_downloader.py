import os
from dataset_builder.downloaders.base import BaseDownloader

class ManualDownloader(BaseDownloader):
    def download(self):
        if self.target_path.exists() and any(self.target_path.iterdir()):
            print(f"[{self.dataset_id}] Manual dataset found at {self.target_path}.")
            return self.target_path
        
        print(f"[{self.dataset_id}] WARNING: Manual dataset '{self.dataset_id}' not found at {self.target_path}.")
        print(f"[{self.dataset_id}] This dataset requires manual downloading. Please check the dataset documentation.")
        print(f"[{self.dataset_id}] The pipeline will skip this dataset and continue.")
        
        return None
