"""
Render all PDF pages to PNG and log cleanly.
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
    word_count = len(text.split())
    print(f"Page {i+1}: {word_count} words saved to {img_path}")

doc.close()
print("All pages successfully rendered.")
