"""
Healthcare Analytics Project — Main Entry Point
=================================================
Run this script to:
  1. Generate synthetic data (if not already present)
  2. Run LMT analysis
  3. Launch the interactive dashboard
"""

import os
import sys
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

def check_dependencies():
    """Check if required packages are installed."""
    required = ["pandas", "numpy", "sklearn", "plotly", "dash", "faker", "dash_bootstrap_components"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    return True


def generate_data():
    """Generate synthetic data if not present."""
    data_files = ["patients.csv", "opd_visits.csv", "admissions.csv",
                  "lab_results.csv", "video_metadata.csv", "daily_transactions.csv"]
    
    all_exist = all(os.path.exists(os.path.join(DATA_DIR, f)) for f in data_files)
    
    if all_exist:
        print("  Data files already exist. Skipping generation.")
        print("  (Delete data/*.csv to regenerate)")
    else:
        print("  Generating synthetic data...")
        sys.path.insert(0, DATA_DIR)
        from data.generate_synthetic_data import main as gen_main
        gen_main()
    print("  Done.\n")


def run_lmt_analysis():
    """Run LMT analysis."""
    print("  Running LMT analysis...")
    from lmt_analysis import run_full_analysis
    results, _, _, _ = run_full_analysis()
    print("  LMT analysis complete.\n")
    return results


def launch_dashboard():
    """Launch the interactive dashboard."""
    print("  Launching dashboard...")
    print("  Open http://127.0.0.1:8050 in your browser")
    from dashboard import app
    app.run(debug=False, port=8050)


if __name__ == "__main__":
    print("=" * 60)
    print("HEALTHCARE ANALYTICS SYSTEM")
    print("Data Mining & Warehouse — LMT Project")
    print("=" * 60)
    
    print("\n[1/4] Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    print("  All dependencies OK.\n")
    
    print("[2/4] Data Generation")
    generate_data()
    
    print("[3/4] LMT Model Training")
    run_lmt_analysis()
    
    print("[4/4] Dashboard Launch")
    launch_dashboard()
