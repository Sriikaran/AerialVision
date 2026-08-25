import os
import json
import cv2
import glob

def generate_visual_inspection(cfg, num_samples=10):
    print("--- Running Visual Inspection ---")
    
    # We need to compare baseline vs SAHI vs TTA vs WBF
    # Assuming predictions are saved in output_dir by the benchmark script
    
    # List all preds json files
    pred_files = glob.glob(os.path.join(cfg["output_dir"], "predictions_*.json"))
    
    if not pred_files:
        print("No prediction files found. Run benchmark first.")
        return
        
    out_dir = os.path.join(cfg["output_dir"], "visual_inspection")
    os.makedirs(out_dir, exist_ok=True)
    
    with open(cfg["test_json"], "r") as f:
        dataset = json.load(f)
        
    images = dataset["images"]
    
    # Pick a few sample images (e.g. the first num_samples)
    sample_images = images[:num_samples]
    
    # Load all predictions
    all_preds = {}
    for pf in pred_files:
        variant_name = os.path.basename(pf).replace("predictions_", "").replace(".json", "")
        with open(pf, "r") as f:
            all_preds[variant_name] = json.load(f)
            
    report_md = "# Visual Inspection Report\n\n"
    report_md += "Comparison of different inference pipelines on sample test images.\n\n"
    
    for img_info in sample_images:
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        
        img_path = os.path.join(cfg["model_config"].split('/')[0], "data/master_dataset", file_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(cfg["test_json"]), file_name)
            
        orig_img = cv2.imread(img_path)
        if orig_img is None:
            continue
            
        report_md += f"## Image ID: {img_id}\n\n"
        
        for variant_name, preds in all_preds.items():
            img = orig_img.copy()
            
            # Find preds for this image
            img_preds = [p for p in preds if p["image_id"] == img_id]
            
            for p in img_preds:
                bbox = p["bbox"]
                score = p["score"]
                
                x1, y1 = int(bbox[0]), int(bbox[1])
                x2, y2 = int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3])
                
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img, f"{score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
            out_name = f"img_{img_id}_{variant_name}.jpg"
            out_path = os.path.join(out_dir, out_name)
            cv2.imwrite(out_path, img)
            
            report_md += f"**{variant_name}** ({len(img_preds)} detections)\n"
            report_md += f"![{variant_name}](file:///{out_path.replace(os.sep, '/')})\n\n"
            
    with open(os.path.join(out_dir, "VISUAL_INSPECTION.md"), "w") as f:
        f.write(report_md)
        
    print(f"Visual inspection saved to {out_dir}")

if __name__ == "__main__":
    from inference.config import CONFIG
    generate_visual_inspection(CONFIG)
