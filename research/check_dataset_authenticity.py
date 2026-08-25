import os
import glob
import json

def check_authenticity():
    base_dir = "d:/detection_msin"
    data_dir = os.path.join(base_dir, "data")
    mock_dir = os.path.join(data_dir, "mock_anti_uav")
    
    real_found = False
    
    # We look for a folder that resembles the real Anti-UAV300 (e.g., train/val/test with many sequences)
    # or just check if mock is the only thing we have.
    for root, dirs, files in os.walk(data_dir):
        if "anti-uav300" in root.lower() or "anti_uav300" in root.lower():
            if len(dirs) > 100: # Real dataset has 300+ sequences
                real_found = True
                break
                
    out = [
        "# Dataset Authenticity Report",
        "",
        "## Dataset Information",
        "- **Dataset name**: Anti-UAV300",
        "- **Source**: https://github.com/ZhaoJ9014/Anti-UAV",
    ]
    
    if real_found:
        out.extend([
            "- **Real vs Mock**: Real",
            "- **Synthetic vs Recorded**: Recorded in wild",
            "- **Benchmark suitability**: Excellent",
            "",
            "## Final Verdict",
            "```text",
            "Suitable for Generalization?",
            "",
            "YES",
            "```"
        ])
        is_real = True
    else:
        out.extend([
            "- **Real vs Mock**: Mock (`mock_anti_uav`)",
            "- **Number of sequences**: 10",
            "- **Synthetic vs Recorded**: Synthetic (Generated via OpenCV)",
            "- **Benchmark suitability**: Unsuitable for real-world generalization claims",
            "",
            "## Final Verdict",
            "```text",
            "Suitable for Generalization?",
            "",
            "NO",
            "```",
            "",
            "> **WARNING**: Real Anti-UAV300 dataset not found. Running a pipeline verification only. No claims about real-world generalization will be made."
        ])
        is_real = False
        
    with open(os.path.join(base_dir, "research", "dataset_authenticity.md"), "w") as f:
        f.write("\n".join(out))
        
    print(f"IS_REAL={is_real}")

if __name__ == "__main__":
    check_authenticity()
