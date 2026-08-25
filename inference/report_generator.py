import os
import json
import glob

def generate_benchmark_report(cfg):
    print("--- Generating Final Benchmark Report ---")
    
    out_dir = cfg["output_dir"]
    if not os.path.exists(out_dir):
        print("No output directory found.")
        return
        
    exp_dirs = glob.glob(os.path.join(out_dir, "*"))
    exp_dirs = [d for d in exp_dirs if os.path.isdir(d) and not os.path.basename(d) in ["confidence_calibration", "failure_analysis", "visual_inspection"]]
    
    results = []
    
    for d in exp_dirs:
        exp_name = os.path.basename(d)
        metrics_path = os.path.join(d, "metrics.json")
        summary_path = os.path.join(d, "summary.md")
        
        if not os.path.exists(metrics_path) or not os.path.exists(summary_path):
            continue
            
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            
        # Parse timings from summary.md (hacky but works if timings not saved separately)
        fps = 0.0
        with open(summary_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                if "**FPS**" in line:
                    fps = float(line.split(":")[1].strip())
                    
        results.append({
            "Variant": exp_name,
            "mAP50-95": metrics.get("mAP50-95", 0),
            "mAP50": metrics.get("mAP50", 0),
            "AP_small": metrics.get("AP_small", 0),
            "Recall_100_max": metrics.get("Recall_100_max", 0),
            "Recall_small": metrics.get("Recall_small", 0),
            "FPS": fps
        })
        
    if not results:
        print("No results to compile.")
        return
        
    # Sort by mAP50 descending
    results.sort(key=lambda x: x["mAP50"], reverse=True)
    
    report_md = "# Full Ablation Benchmark Results\n\n"
    report_md += "| Pipeline Variant | mAP (50:95) | mAP50 | AP Small | Max Recall | Recall Small | FPS |\n"
    report_md += "|---|---|---|---|---|---|---|\n"
    
    for r in results:
        report_md += f"| {r['Variant']} | {r['mAP50-95']:.4f} | {r['mAP50']:.4f} | {r['AP_small']:.4f} | {r['Recall_100_max']:.4f} | {r['Recall_small']:.4f} | {r['FPS']:.2f} |\n"
        
    report_path = os.path.join(out_dir, "BENCHMARK_RESULTS.md")
    with open(report_path, "w") as f:
        f.write(report_md)
        
    print(f"Benchmark results compiled to {report_path}")

if __name__ == "__main__":
    from inference.config import CONFIG
    generate_benchmark_report(CONFIG)
