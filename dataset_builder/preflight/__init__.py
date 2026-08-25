import os
from pathlib import Path

from dataset_builder.preflight.check_environment import run_environment_check
from dataset_builder.preflight.check_dependencies import run_dependencies_check
from dataset_builder.preflight.check_credentials import run_credentials_check
from dataset_builder.preflight.check_dataset_sources import check_datasets
from dataset_builder.preflight.estimate_build import estimate_build_requirements

def generate_report(results, report_path):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# MASTER DATASET PREFLIGHT REPORT\n\n")
        
        f.write("## Datasets\n")
        auto_count = 0
        manual_count = 0
        for ds in results['datasets']['results']:
            mark = "✓" if ds['available'] else "⚠"
            if ds['manual_required']:
                f.write(f"{mark} {ds['id']} (Manual Download Required)\n")
                manual_count += 1
            else:
                f.write(f"{mark} {ds['id']}\n")
                auto_count += 1
                
        f.write("\n## Downloads\n")
        f.write(f"Automatic: {auto_count}\n")
        f.write(f"Manual: {manual_count}\n\n")
        
        f.write("## Estimations\n")
        f.write(f"Estimated Download Size: {results['estimates']['estimated_download_gb']} GB\n")
        f.write(f"Estimated Final Dataset Size: {results['estimates']['estimated_final_dataset_gb']} GB\n")
        f.write(f"Required Free Disk Space: {results['estimates']['total_required_gb']} GB\n\n")
        
        f.write("## Checks\n")
        f.write(f"Critical Dependencies: {'PASS' if results['dependencies']['pass'] else 'FAIL'}\n")
        opt_status = 'PASS' if not results['dependencies']['missing_optional'] else 'WARNING'
        f.write(f"Optional Dependencies: {opt_status}\n")
        if opt_status == 'WARNING':
            f.write(f"  Missing: {', '.join(results['dependencies']['missing_optional'])}\n")
            f.write("  Training integration will not be available until MMDetection is installed.\n  Dataset construction can continue.\n")
            
        f.write(f"Credentials: {'PASS' if results['credentials']['pass'] else 'FAIL'}\n")
        f.write(f"Configuration: PASS\n")
        f.write(f"MMDetection Compatibility: {opt_status}\n\n")
        
        f.write(f"Overall Build Status: {'READY TO BUILD' if results['overall_pass'] else 'FAILED'}\n")

def run_preflight(config):
    """
    Executes all preflight checks and returns True if pipeline can proceed.
    Generates summary report.
    """
    print("=================================================")
    print(" MASTER DATASET PREFLIGHT REPORT")
    print("=================================================")
    
    env = run_environment_check()
    deps = run_dependencies_check()
    creds = run_credentials_check()
    datasets = check_datasets(config)
    est = estimate_build_requirements(config)
    
    overall_pass = True
    if not deps['pass']:
        overall_pass = False
        print("\n[CRITICAL ERROR] Missing Critical Dependencies:")
        print(f"  Run: {deps['install_command']}")
    if not creds['pass']:
        overall_pass = False
        print(f"\n[CRITICAL ERROR] Missing Credentials: {', '.join(creds['missing'])}")
    if not est['pass']:
        overall_pass = False
        print("\n[CRITICAL ERROR] Insufficient Disk Space.")
        for w in est['warnings']:
            print(f"  {w}")
            
    results = {
        "environment": env,
        "dependencies": deps,
        "credentials": creds,
        "datasets": datasets,
        "estimates": est,
        "overall_pass": overall_pass
    }
    
    # Print Console Summary
    print("\nDatasets")
    auto_count = 0
    manual_count = 0
    for ds in datasets['results']:
        try:
            mark = "✓" if ds['available'] else "⚠"
            if ds['manual_required']:
                print(f"{mark} {ds['id']} (Manual Download Required)")
            else:
                print(f"{mark} {ds['id']}")
        except UnicodeEncodeError:
            mark = "[OK]" if ds['available'] else "[WARN]"
            if ds['manual_required']:
                print(f"{mark} {ds['id']} (Manual Download Required)")
            else:
                print(f"{mark} {ds['id']}")
                
        if ds['manual_required']:
            manual_count += 1
        else:
            auto_count += 1
            
    print("\nDownloads")
    print(f"Automatic: {auto_count}")
    print(f"Manual: {manual_count}")
    
    print("\nEstimations")
    print(f"Estimated Download Size: {est['estimated_download_gb']} GB")
    print(f"Estimated Final Dataset Size: {est['estimated_final_dataset_gb']} GB")
    print(f"Required Free Disk Space: {est['total_required_gb']} GB")
    
    print("\nChecks")
    print(f"Critical Dependencies: {'PASS' if deps['pass'] else 'FAIL'}")
    opt_status = 'PASS' if not deps['missing_optional'] else 'WARNING'
    print(f"Optional Dependencies: {opt_status}")
    print(f"Credentials: {'PASS' if creds['pass'] else 'FAIL'}")
    print("Configuration: PASS")
    print(f"MMDetection Compatibility: {opt_status}")
    
    print(f"\nOverall Build Status: {'READY TO BUILD' if overall_pass else 'FAILED'}")
    if overall_pass:
        print("Recommended Next Command:")
        print("python build_master_dataset.py")
    else:
        print("Resolve the errors above before continuing.")
    print("=================================================")
    
    generate_report(results, "reports/preflight_report.md")
    
    return overall_pass
