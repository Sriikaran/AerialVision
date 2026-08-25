import os
import time
from pathlib import Path

from dataset_builder.download.cache import CacheManager
from dataset_builder.download.providers.kaggle_provider import KaggleProvider
from dataset_builder.download.providers.roboflow_provider import RoboflowProvider
from dataset_builder.download.providers.github_provider import GithubProvider
from dataset_builder.download.providers.manual_provider import ManualProvider, LocalProvider

def get_provider(dataset_config, raw_dir):
    stype = dataset_config.get('source_type')
    if stype == 'kaggle':
        return KaggleProvider(dataset_config, raw_dir)
    elif stype == 'roboflow':
        return RoboflowProvider(dataset_config, raw_dir)
    elif stype == 'github':
        return GithubProvider(dataset_config, raw_dir)
    elif stype == 'manual':
        return ManualProvider(dataset_config, raw_dir)
    elif stype == 'local':
        return LocalProvider(dataset_config, raw_dir)
    else:
        raise ValueError(f"Unknown source_type '{stype}'")

class DownloadManager:
    def __init__(self, config, raw_dir="data/raw"):
        self.config = config
        self.raw_dir = Path(raw_dir)
        self.cache_manager = CacheManager(self.raw_dir)
        self.report_data = []
        
    def generate_manual_fallback(self, ds_config):
        fallback_file = Path("MANUAL_DOWNLOAD_INSTRUCTIONS.md")
        ds_id = ds_config['id']
        with open(fallback_file, "w") as f:
            f.write(f"# Manual Download Required for {ds_id}\n\n")
            f.write("The automated download has failed after multiple retries.\n\n")
            f.write(f"**URL**: {ds_config.get('path', ds_config.get('url', 'Unknown'))}\n")
            f.write(f"**Expected Archive**: `data/raw/{ds_id}.zip` (or similar format)\n")
            f.write(f"**Expected Directory after Extraction**: `data/raw/{ds_id}`\n\n")
            f.write("Once you place the file correctly, run the pipeline again with `--stage download` or `--resume`.\n")
        print(f"\n[FATAL] Automatic download failed. Instructions written to {fallback_file}")
        
    def generate_report(self):
        report_path = Path("reports/download_report.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            f.write("# MASTER DATASET DOWNLOAD REPORT\n\n")
            f.write("| Dataset | Provider | Status | Cache Hit | Resume Used | Download Time (s) | Extracted |\n")
            f.write("|---------|----------|--------|-----------|-------------|-------------------|-----------|\n")
            for r in self.report_data:
                f.write(f"| {r['dataset']} | {r['provider']} | {r['status']} | {r['cache_hit']} | {r['resume_used']} | {r['dl_time']:.1f} | {r['extracted']} |\n")
                
    def download_all(self):
        datasets = self.config.get('datasets', [])
        
        for ds in datasets:
            ds_id = ds['id']
            if not ds.get('enabled', True):
                print(f"\n--- Skipping Disabled Dataset: {ds_id} ---")
                continue
            stype = ds.get('source_type')
            print(f"\n--- Processing Dataset: {ds_id} ---")
            
            provider = get_provider(ds, str(self.raw_dir))
            
            report_entry = {
                "dataset": ds_id,
                "provider": stype,
                "status": "FAIL",
                "cache_hit": False,
                "resume_used": False,
                "dl_time": 0,
                "extracted": False
            }
            
            expected_archive = f"{ds_id}.zip" if stype in ['kaggle', 'github'] else None
            
            # 1. Check Cache
            is_cached, is_extracted, cached_archive = self.cache_manager.check_cache(ds_id, expected_archive)
            
            if is_extracted:
                print(f"[{ds_id}] Dataset fully extracted in cache. Skipping download.")
                report_entry["status"] = "PASS"
                report_entry["cache_hit"] = True
                report_entry["extracted"] = True
                self.report_data.append(report_entry)
                continue
                
            start_time = time.time()
            
            try:
                # 2. Download or Resume
                if is_cached and cached_archive:
                    print(f"[{ds_id}] Archive found but not extracted. Attempting resume/verify...")
                    report_entry["resume_used"] = True
                    provider.resume()
                else:
                    provider.download()
                    
                # 3. Verify Checksum
                if not provider.verify():
                    print(f"[{ds_id}] Checksum failed! Corrupted archive. Deleting and redownloading...")
                    if hasattr(provider, 'archive_path') and provider.archive_path.exists():
                        provider.archive_path.unlink()
                    provider.download()
                    if not provider.verify():
                        raise Exception("Checksum failed again after redownload.")
                        
                # 4. Extract
                target_dir = provider.extract()
                if target_dir and target_dir.exists():
                    report_entry["extracted"] = True
                    report_entry["status"] = "PASS"
                    
            except Exception as e:
                print(f"[{ds_id}] ERROR: {str(e)}")
                self.generate_manual_fallback(ds)
                # Keep executing to try other datasets, or fail fast?
                # Usually we want to fail fast if a download completely breaks.
                report_entry["status"] = "FAIL_MANUAL_REQUIRED"
                self.report_data.append(report_entry)
                self.generate_report()
                raise e
                
            report_entry["dl_time"] = time.time() - start_time
            self.report_data.append(report_entry)
            
        self.generate_report()
