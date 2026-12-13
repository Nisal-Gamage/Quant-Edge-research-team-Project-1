"""
Submission Packager for Quant Edge 1.0 CSE Portfolio Risk Framework.

Creates a clean, reproducible ZIP archive containing:
- config.py, main.py, requirements.txt, README.md, AI_USE.md, FINAL_REPORT.md,
  FINAL_REPORT_QA.md, FINAL_REPRODUCIBILITY_REPORT.md
- data/ (raw and clean)
- src/ (all modules)
- tests/ (all 12 test modules)
- figures/ (all 5 publication figures)
- results/ (audit and tables)
- report/ (PDF, HTML, CSS)
- scripts/ (builder scripts)

Excludes:
- .git, __pycache__, *.pyc, .pytest_cache, temporary files
"""

import os
import zipfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_NAME = "Quant_Edge_1.0_Submission.zip"
ZIP_PATH = os.path.join(BASE_DIR, ZIP_NAME)

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", ".idea", ".vscode"}
EXCLUDE_EXTS = {".pyc", ".pyo", ".pyd", ".log", ".tmp"}


def package_submission():
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)

    print(f"Packaging repository into {ZIP_PATH}...")
    file_count = 0

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zipf:
        for root, dirs, files in os.walk(BASE_DIR):
            # Prune excluded directories in-place
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.startswith(".")]

            for f in files:
                if f == ZIP_NAME:
                    continue
                _, ext = os.path.splitext(f)
                if ext in EXCLUDE_EXTS or f.startswith("."):
                    continue

                abs_fp = os.path.join(root, f)
                rel_fp = os.path.relpath(abs_fp, BASE_DIR)

                zipf.write(abs_fp, arcname=rel_fp)
                file_count += 1

    size_bytes = os.path.getsize(ZIP_PATH)
    size_mb = size_bytes / (1024.0 * 1024.0)

    print("=" * 60)
    print(f"SUBMISSION ARCHIVE CREATED: {ZIP_NAME}")
    print(f"TOTAL FILES PACKAGED: {file_count}")
    print(f"ARCHIVE SIZE: {size_mb:.2f} MB ({size_bytes:,} bytes)")
    print(f"SIZE CONSTRAINT (<= 25 MB): {'PASSED' if size_mb <= 25.0 else 'FAILED'}")
    print("=" * 60)

    return ZIP_PATH, size_mb


if __name__ == "__main__":
    package_submission()
