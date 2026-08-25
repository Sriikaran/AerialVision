from abc import ABC, abstractmethod
from pathlib import Path

class BaseProvider(ABC):
    def __init__(self, dataset_config, raw_dir="data/raw"):
        self.config = dataset_config
        self.dataset_id = dataset_config['id']
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.target_dir = self.raw_dir / self.dataset_id
        
    @abstractmethod
    def download(self):
        """Downloads the dataset archive. May wrap resume()."""
        pass
        
    @abstractmethod
    def resume(self):
        """Resumes a partial download."""
        pass
        
    @abstractmethod
    def verify(self):
        """Verifies the archive checksum."""
        pass
        
    @abstractmethod
    def extract(self):
        """Extracts the archive to the target directory."""
        pass
