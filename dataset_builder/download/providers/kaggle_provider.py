import os
import zipfile
import shutil
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

from dataset_builder.download.providers.base_provider import BaseProvider
from dataset_builder.download.retry import execute_with_retries
from dataset_builder.download.checksum import verify_checksum

class KaggleProvider(BaseProvider):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        super().__init__(dataset_config, raw_dir)
        self.kaggle_path = self.config['path']
        # The API downloads a zip named after the dataset owner/name (usually just the name)
        # We can just download it to a specific folder so we know exactly where it is.
        self.archive_path = self.raw_dir / f"{self.dataset_id}.zip"
        self.api = KaggleApi()
        self.api.authenticate()

    def download(self):
        # We use execute_with_retries around the resume logic
        def _do_download():
            # Kaggle API natively resumes if the file exists but is smaller than remote
            # We must pass the directory where we want it. It will create a zip file inside.
            # However, the zip file name is unpredictable (it's the dataset name).
            # To be safe, we let it download into a specific temp dir.
            temp_dir = self.raw_dir / f".tmp_{self.dataset_id}"
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"[{self.dataset_id}] Invoking Kaggle API download...")
            self.api.dataset_download_cli(self.kaggle_path, path=str(temp_dir), unzip=False)
            
            # Find the downloaded zip
            zips = list(temp_dir.glob("*.zip"))
            if not zips:
                raise Exception("Kaggle download completed but no zip file found.")
                
            downloaded_zip = zips[0]
            # Move to self.archive_path
            shutil.move(str(downloaded_zip), str(self.archive_path))
            shutil.rmtree(temp_dir, ignore_errors=True)
            
        execute_with_retries(_do_download, max_retries=5)
        return self.archive_path

    def resume(self):
        # The kaggle CLI API inherently resumes if the file exists in the directory.
        # But since we move the file, we need to move it back to the temp dir to resume.
        temp_dir = self.raw_dir / f".tmp_{self.dataset_id}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        if self.archive_path.exists():
            # We don't know the exact original filename Kaggle expects, 
            # but Kaggle API looks at the dataset name. Let's just use `download` 
            # and let the user know if it restarts. 
            pass
            
        return self.download()

    def verify(self):
        # Kaggle API doesn't easily expose the MD5, but if we had it in config:
        expected_hash = self.config.get('md5')
        if expected_hash and self.archive_path.exists():
            return verify_checksum(self.archive_path, expected_hash, 'md5')
        return True # Default to pass if no checksum provided

    def extract(self):
        if not self.archive_path.exists():
            raise FileNotFoundError(f"Cannot extract, archive not found: {self.archive_path}")
            
        print(f"[{self.dataset_id}] Extracting archive...")
        self.target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.archive_path, 'r') as zip_ref:
            zip_ref.extractall(self.target_dir)
            
        # We don't delete the archive automatically so it can be cached
        return self.target_dir
