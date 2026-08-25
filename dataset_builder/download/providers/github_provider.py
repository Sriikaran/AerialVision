import os
import shutil
import zipfile
import requests
from pathlib import Path

from dataset_builder.download.providers.base_provider import BaseProvider
from dataset_builder.download.retry import execute_with_retries

class GithubProvider(BaseProvider):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        super().__init__(dataset_config, raw_dir)
        self.repo = self.config.get('repo')
        self.branch = self.config.get('branch', 'main')
        self.url = f"https://github.com/{self.repo}/archive/refs/heads/{self.branch}.zip"
        self.archive_path = self.raw_dir / f"{self.dataset_id}.zip"

    def download(self):
        def _do_download():
            print(f"[{self.dataset_id}] Downloading Github dataset: {self.repo}...")
            
            # Support partial resume via Range header
            headers = {}
            mode = "wb"
            if self.archive_path.exists():
                downloaded_bytes = self.archive_path.stat().st_size
                headers['Range'] = f"bytes={downloaded_bytes}-"
                mode = "ab"
                
            response = requests.get(self.url, headers=headers, stream=True)
            
            if response.status_code == 416:
                # Requested range not satisfiable -> Already fully downloaded
                return self.archive_path
                
            response.raise_for_status()
            
            with open(self.archive_path, mode) as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        
        execute_with_retries(_do_download, max_retries=5)
        return self.archive_path

    def resume(self):
        return self.download()

    def verify(self):
        return True

    def extract(self):
        if not self.archive_path.exists():
            raise FileNotFoundError(f"Archive not found: {self.archive_path}")
            
        print(f"[{self.dataset_id}] Extracting archive...")
        self.target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.archive_path, 'r') as zip_ref:
            # GitHub zips include a root directory named after the repo-branch
            # We want to flatten it or just extract as is.
            zip_ref.extractall(self.target_dir)
            
        return self.target_dir
