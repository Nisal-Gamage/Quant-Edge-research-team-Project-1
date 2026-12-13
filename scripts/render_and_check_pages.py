"""
Render and check hardened PDF pages.
"""

import os
import pymupdf

pdf_path = os.path.join("report", "Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf")
doc = pymupdf.open(pdf_path)
out_dir = os.path.join("report", "hardened_pages")
os.makedirs(out_dir, exist_ok=True)

print(f"Auditing {len(doc)} pages of hardened report...")

for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=150)
    img_path = os.path.join(out_dir, f"page_{i+1}.png")
    pix.save(img_path)
    text = page.get_text().strip()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    first = lines[0] if lines else "EMPTY"
    last = lines[-1] if lines else "EMPTY"
    print(f"Page {i+1}: {len(text.split())} words | First: '{first[:45]}' | Last: '{last[:45]}'")

doc.close()
print("All pages successfully rendered.")
