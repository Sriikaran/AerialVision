from pathlib import Path
from dataset_builder.download.providers.base_provider import BaseProvider

class ManualProvider(BaseProvider):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        super().__init__(dataset_config, raw_dir)
        self.source_path = Path(self.config.get('path', str(Path(raw_dir) / self.dataset_id)))
        
    def download(self):
        if not self.source_path.exists():
            print(f"[{self.dataset_id}] [ERROR] Manual dataset not found at {self.source_path}")
            return None
            
        print(f"[{self.dataset_id}] Verified manual dataset at {self.source_path}")
        return self.source_path

    def resume(self):
        return self.download()

    def verify(self):
        return self.source_path.exists()

    def extract(self):
        # Already extracted/placed manually
        return self.source_path

class LocalProvider(BaseProvider):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        super().__init__(dataset_config, raw_dir)
        self.source_path = Path(self.config.get('path', f"datasets/{self.dataset_id}"))
        
    def download(self):
        if not self.source_path.exists():
            print(f"[{self.dataset_id}] [ERROR] Local dataset not found at {self.source_path}")
            return None
            
        print(f"[{self.dataset_id}] Verified local dataset at {self.source_path}")
        return self.source_path

    def resume(self):
        return self.download()

    def verify(self):
        return self.source_path.exists()

    def extract(self):
        return self.source_path
