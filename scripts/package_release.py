import os
import shutil
import zipfile
import hashlib

def get_file_hash(filepath):
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def package_submission():
    base_dir = os.path.abspath(".")
    release_dir = os.path.join(base_dir, "Quant_Edge_1.0_Trivia_Titans_Final")
    zip_path = os.path.join(base_dir, "Quant_Edge_1.0_Trivia_Titans_Final.zip")

    if os.path.exists(release_dir):
        shutil.rmtree(release_dir)
    if os.path.exists(zip_path):
        os.remove(zip_path)

    os.makedirs(release_dir, exist_ok=True)

    # Dedicated submission folders for judges
    report_dir = os.path.join(release_dir, "01_Report")
    docs_dir = os.path.join(release_dir, "05_Documentation")
    os.makedirs(report_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    # Copy 01_Report
    shutil.copy2("report/Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf", report_dir)
    shutil.copy2("report/Quant_Edge_1.0_Trivia_Titans_Final_Report.html", report_dir)
    shutil.copy2("FINAL_REPORT.md", report_dir)

    # Copy 05_Documentation
    doc_files = [
        "README.md",
        "FINAL_REPORT.md",
        "FINAL_REPORT_AUDIT.md",
        "FINAL_NUMBER_AUDIT.csv",
        "FINAL_HOSTILE_JUDGE_AUDIT.md",
        "AI_DISCLOSURE.md",
        "FINAL_SUBMISSION_CHECKLIST.md",
        "FINAL_RELEASE_STATUS.md",
        "FINAL_REPRODUCIBILITY_REPORT.md"
    ]
    for df in doc_files:
        if os.path.exists(df):
            shutil.copy2(df, docs_dir)

    # Root files in release directory for direct out-of-the-box execution
    for f in ["main.py", "config.py", "requirements.txt", "README.md", "FINAL_REPORT.md", 
             "FINAL_REPORT_AUDIT.md", "FINAL_NUMBER_AUDIT.csv", "FINAL_HOSTILE_JUDGE_AUDIT.md",
             "AI_DISCLOSURE.md", "FINAL_SUBMISSION_CHECKLIST.md", "FINAL_RELEASE_STATUS.md",
             "FINAL_REPRODUCIBILITY_REPORT.md"]:
        if os.path.exists(f):
            shutil.copy2(f, release_dir)

    # Root directories for direct python main.py and pytest tests/ execution
    for d in ["src", "tests", "data", "results", "figures", "scripts"]:
        dest = os.path.join(release_dir, d)
        if not os.path.exists(dest):
            shutil.copytree(d, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.tmp"))

    # Copy clean report directory to root
    report_dest = os.path.join(release_dir, "report")
    os.makedirs(report_dest, exist_ok=True)
    shutil.copy2("report/Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf", report_dest)
    shutil.copy2("report/Quant_Edge_1.0_Trivia_Titans_Final_Report.html", report_dest)
    shutil.copy2("report/hardened_publication.css", report_dest)

    print("Release directory structure populated successfully with fully runnable root.")

    # Create ZIP archive
    print(f"Creating ZIP archive: {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zipf:
        for root, dirs, files in os.walk(release_dir):
            for file in files:
                file_full = os.path.join(root, file)
                rel_path = os.path.relpath(file_full, base_dir)
                zipf.write(file_full, rel_path)

    zip_size_bytes = os.path.getsize(zip_path)
    zip_size_mb = zip_size_bytes / (1024 * 1024)
    print(f"ZIP archive created successfully: {zip_size_mb:.2f} MB ({zip_size_bytes:,} bytes)")
    print(f"SHA-256 of ZIP: {get_file_hash(zip_path)}")
    print(f"Meets <= 25 MB requirement: {'YES' if zip_size_mb <= 25.0 else 'NO'}")

if __name__ == "__main__":
    package_submission()
