"""
Dump PDF text cleanly to a UTF-8 text file.
"""

import os
import pymupdf

pdf_path = os.path.join("report", "Quant_Edge_1.0_Final_Report.pdf")
doc = pymupdf.open(pdf_path)

out_txt = os.path.join("report", "pdf_extracted_text.txt")
with open(out_txt, "w", encoding="utf-8") as f:
    for i, page in enumerate(doc):
        f.write(f"\n==================== PAGE {i+1} (Words: {len(page.get_text().split())}) ====================\n")
        f.write(page.get_text())

doc.close()
print("Saved extracted PDF text to", out_txt)
