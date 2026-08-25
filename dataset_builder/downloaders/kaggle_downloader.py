import os
import shutil
import kagglehub
from dataset_builder.downloaders.base import BaseDownloader

class KaggleDownloader(BaseDownloader):
    def download(self):
        if self.target_path.exists() and any(self.target_path.iterdir()):
            print(f"[{self.dataset_id}] Dataset already exists at {self.target_path}. Skipping download.")
            return self.target_path
        
        kaggle_path = self.config['path']
        print(f"[{self.dataset_id}] Downloading Kaggle dataset: {kaggle_path} via kagglehub...")
        
        # kagglehub handles the KAGGLE_USERNAME and KAGGLE_KEY from the environment
        downloaded_path = kagglehub.dataset_download(kaggle_path)
        
        print(f"[{self.dataset_id}] Downloaded to cache: {downloaded_path}. Copying to {self.target_path}...")
        self.target_path.mkdir(parents=True, exist_ok=True)
        shutil.copytree(downloaded_path, self.target_path, dirs_exist_ok=True)
        
        print(f"[{self.dataset_id}] Kaggle dataset ready at {self.target_path}")
        return self.target_path
