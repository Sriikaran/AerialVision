import os
import shutil
from pathlib import Path
from roboflow import Roboflow

from dataset_builder.download.providers.base_provider import BaseProvider
from dataset_builder.download.retry import execute_with_retries
from dataset_builder.download.checksum import verify_checksum

class RoboflowProvider(BaseProvider):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        super().__init__(dataset_config, raw_dir)
        self.rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY"))
        
    def download(self):
        def _do_download():
            print(f"[{self.dataset_id}] Downloading Roboflow dataset: {self.config['workspace']}/{self.config['project']} v{self.config['version']}...")
            project = self.rf.workspace(self.config['workspace']).project(self.config['project'])
            version = project.version(self.config['version'])
            
            # Roboflow SDK natively downloads and extracts directly to the target folder
            dataset = version.download(self.config['format'], location=str(self.target_dir))
            
        execute_with_retries(_do_download, max_retries=5)
        return self.target_dir

    def resume(self):
        # Roboflow SDK handles its own downloading, typically pre-signed URLs which don't support resume well.
        # We just retry the download
        return self.download()

    def verify(self):
        return True

    def extract(self):
        # Roboflow SDK extracts automatically
        return self.target_dir
