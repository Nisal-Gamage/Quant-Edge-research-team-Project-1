"""
Inspect every page of the hardened PDF and write detailed report to text file.
"""

import os
import pymupdf

pdf_path = os.path.join("report", "Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf")
doc = pymupdf.open(pdf_path)

out_txt = os.path.join("report", "hardened_pages_summary.txt")

with open(out_txt, "w", encoding="utf-8") as f:
    f.write(f"TOTAL PHYSICAL PAGES: {len(doc)}\n\n")
    for i, page in enumerate(doc):
        text = page.get_text()
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        f.write(f"==================== PAGE {i+1} (Words: {len(text.split())}) ====================\n")
        f.write(f"First 3 lines:\n")
        for line in lines[:3]:
            f.write(f"  {line}\n")
        f.write(f"Last 3 lines:\n")
        for line in lines[-3:]:
            f.write(f"  {line}\n")
        f.write("\nFull Page Text:\n")
        f.write(text)
        f.write("\n\n")

doc.close()
print("Wrote hardened pages summary to", out_txt)
