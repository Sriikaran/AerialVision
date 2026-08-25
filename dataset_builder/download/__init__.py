from dataset_builder.download.download_manager import DownloadManager

def run_download_stage(config):
    manager = DownloadManager(config)
    manager.download_all()
