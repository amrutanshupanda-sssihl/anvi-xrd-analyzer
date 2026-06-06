#!/usr/bin/env python3
"""
XRD·AI — Startup Script
========================
Run this file to check dependencies and launch the web server.
Usage:  python run.py
"""

import sys
import subprocess
import os

REQUIRED = {
    "flask":        "flask",
    "pandas":       "pandas",
    "numpy":        "numpy",
    "matplotlib":   "matplotlib",
    "scipy":        "scipy",
    "sklearn":      "scikit-learn",
    "seaborn":      "seaborn",
}

BANNER = r"""
  ╔═══════════════════════════════════════════╗
  ║          XRD·AI  —  Diffraction           ║
  ║        AI-Enhanced XRD Analyzer           ║
  ╚═══════════════════════════════════════════╝
"""

def check_python():
    major, minor = sys.version_info[:2]
    print(f"  Python {major}.{minor} detected", end="")
    if major < 3 or (major == 3 and minor < 8):
        print("  ✗  (Python 3.8+ required)")
        sys.exit(1)
    print("  ✓")

def check_install_packages():
    missing = []
    for import_name, pip_name in REQUIRED.items():
        try:
            __import__(import_name)
            print(f"  ✓  {pip_name}")
        except ImportError:
            print(f"  ✗  {pip_name}  ← missing")
            missing.append(pip_name)

    if missing:
        print(f"\n  Installing {len(missing)} missing package(s)…\n")
        cmd = [sys.executable, "-m", "pip", "install"] + missing
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print("\n  Installation failed. Try manually:\n")
            print(f"    pip install {' '.join(missing)}\n")
            sys.exit(1)
        print("\n  All packages installed successfully.\n")

def check_templates():
    """Ensure templates/index.html exists — auto-fix if index.html is in root folder."""
    import shutil
    here     = os.path.dirname(os.path.abspath(__file__))
    tmpl_dir = os.path.join(here, "templates")
    tmpl     = os.path.join(tmpl_dir, "index.html")
    root_html = os.path.join(here, "index.html")

    if os.path.exists(tmpl):
        print("  ✓  templates/index.html found")
        return

    # Auto-fix: index.html is in root folder — move it into templates/
    if os.path.exists(root_html):
        os.makedirs(tmpl_dir, exist_ok=True)
        shutil.copy2(root_html, tmpl)
        print(f"  ✓  Moved index.html → templates/index.html (auto-fixed)")
        return

    # Nothing found anywhere — download from outputs or give clear instructions
    print(f"\n  ✗  index.html not found in either:")
    print(f"       {tmpl}")
    print(f"       {root_html}")
    print(f"\n  Fix: Put your index.html file inside the 'templates' subfolder:")
    print(f"       {tmpl_dir}\\index.html\n")
    sys.exit(1)

def launch():
    import webbrowser, threading, time

    def open_browser():
        time.sleep(1.5)
        webbrowser.open("http://localhost:5050")

    threading.Thread(target=open_browser, daemon=True).start()

    # Import and run the Flask app
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)

    from app import app
    print("\n  Server running at  http://localhost:5050")
    print("  Press  Ctrl+C  to stop.\n")
    app.run(debug=False, port=5050, host="127.0.0.1")

if __name__ == "__main__":
    print(BANNER)

    print("  Checking Python version…")
    check_python()

    print("\n  Checking dependencies…")
    check_install_packages()

    print("\n  Checking project files…")
    check_templates()

    print("\n  Launching server and opening browser…\n")
    launch()
