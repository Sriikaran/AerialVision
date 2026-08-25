from dataset_builder.downloaders.kaggle_downloader import KaggleDownloader
from dataset_builder.downloaders.manual_downloader import ManualDownloader
from dataset_builder.downloaders.local_downloader import LocalDownloader
from dataset_builder.downloaders.github_downloader import GithubDownloader
from dataset_builder.downloaders.roboflow_downloader import RoboflowDownloader

def get_downloader(dataset_config, output_dir):
    source_type = dataset_config.get('source_type')
    
    if source_type == 'kaggle':
        return KaggleDownloader(dataset_config, output_dir)
    elif source_type == 'manual':
        return ManualDownloader(dataset_config, output_dir)
    elif source_type == 'local':
        return LocalDownloader(dataset_config, output_dir)
    elif source_type == 'github':
        return GithubDownloader(dataset_config, output_dir)
    elif source_type == 'roboflow':
        return RoboflowDownloader(dataset_config, output_dir)
    else:
        raise ValueError(f"Unknown source_type '{source_type}' for dataset '{dataset_config['id']}'")
