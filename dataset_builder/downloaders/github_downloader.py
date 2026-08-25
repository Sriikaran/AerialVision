import os
import subprocess
from dataset_builder.downloaders.base import BaseDownloader

class GithubDownloader(BaseDownloader):
    def download(self):
        if self.target_path.exists() and any(self.target_path.iterdir()):
            print(f"[{self.dataset_id}] GitHub dataset already exists at {self.target_path}. Skipping.")
            return self.target_path
            
        repo_url = self.config['path']
        print(f"[{self.dataset_id}] Cloning GitHub repository: {repo_url}...")
        
        try:
            subprocess.run(["git", "clone", repo_url, str(self.target_path)], check=True)
            print(f"[{self.dataset_id}] GitHub dataset cloned to {self.target_path}")
            return self.target_path
        except subprocess.CalledProcessError as e:
            print(f"[{self.dataset_id}] ERROR: Failed to clone repository. {e}")
            return None
