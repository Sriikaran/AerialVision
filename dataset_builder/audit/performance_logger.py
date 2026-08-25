import time
import tracemalloc
import psutil
import os
import json
from pathlib import Path
from typing import Callable, Any, Dict

class PerformanceLogger:
    def __init__(self, reports_dir: str):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file_md = self.reports_dir / "performance_metrics.md"
        self.metrics_file_json = self.reports_dir / "json" / "performance_metrics.json"
        
        (self.reports_dir / "json").mkdir(parents=True, exist_ok=True)
        
        self.metrics: Dict[str, Any] = {}
        
        # Load existing metrics if present
        if self.metrics_file_json.exists():
            try:
                with open(self.metrics_file_json, 'r', encoding='utf-8') as f:
                    self.metrics = json.load(f)
            except Exception:
                pass
        
        if not self.metrics_file_md.exists():
            with open(self.metrics_file_md, 'w', encoding='utf-8') as f:
                f.write("# Performance Metrics\n\n")
                f.write("| Module | Execution Time (s) | Peak Memory (MB) | Files Processed | Throughput (files/s) |\n")
                f.write("|---|---|---|---|---|\n")

    def log_metric(self, module_name: str, execution_time: float, peak_memory_mb: float, files_processed: int):
        throughput = files_processed / execution_time if execution_time > 0 else 0
        
        self.metrics[module_name] = {
            "execution_time_seconds": execution_time,
            "peak_memory_mb": peak_memory_mb,
            "files_processed": files_processed,
            "throughput": throughput
        }
        
        # Append to MD
        with open(self.metrics_file_md, 'a', encoding='utf-8') as f:
            f.write(f"| {module_name} | {execution_time:.2f} | {peak_memory_mb:.2f} | {files_processed} | {throughput:.2f} |\n")
            
        # Update JSON
        with open(self.metrics_file_json, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=4)

def track_performance(module_name: str, reports_dir: str = "data/reports"):
    """Decorator to track performance of audit modules."""
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            logger = PerformanceLogger(reports_dir)
            
            # Start tracking
            tracemalloc.start()
            start_time = time.time()
            
            # Execute function
            result = func(*args, **kwargs)
            
            # Stop tracking
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            end_time = time.time()
            
            execution_time = end_time - start_time
            peak_memory_mb = peak / (1024 * 1024)
            
            # Extract files processed if returned, otherwise default to 0
            files_processed = 0
            actual_result = result
            if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], int):
                actual_result = result[0]
                files_processed = result[1]
                
            logger.log_metric(module_name, execution_time, peak_memory_mb, files_processed)
            
            return actual_result
        return wrapper
    return decorator
