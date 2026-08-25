from abc import ABC, abstractmethod
import os
from pathlib import Path

class BaseDownloader(ABC):
    """
    Abstract base class for all dataset downloaders.
    """
    def __init__(self, dataset_config, output_dir):
        """
        :param dataset_config: dict representing a dataset from datasets.yaml
        :param output_dir: Base directory where datasets are stored
        """
        self.config = dataset_config
        self.output_dir = Path(output_dir)
        self.dataset_id = self.config['id']
        self.target_path = self.output_dir / self.dataset_id

    @abstractmethod
    def download(self):
        """
        Downloads the dataset and returns the path to the downloaded dataset.
        If the dataset is already present, it should gracefully skip downloading.
        :return: Path object to the dataset directory.
        """
        pass
