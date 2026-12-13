"""
Audit current PDF page-by-page.
Extract text and render images of pages for visual inspection.
"""

import os
import pymupdf

pdf_path = os.path.join("report", "Quant_Edge_1.0_Final_Report.pdf")
doc = pymupdf.open(pdf_path)

print(f"Total pages: {len(doc)}")

audit_img_dir = os.path.join("report", "audit_pages")
os.makedirs(audit_img_dir, exist_ok=True)

for i, page in enumerate(doc):
    text = page.get_text()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    first_line = lines[0] if lines else "EMPTY"
    last_line = lines[-1] if lines else "EMPTY"
    word_count = len(text.split())
    print(f"Page {i+1}: {word_count} words | First: '{first_line[:50]}' | Last: '{last_line[:50]}'")
    
    # Render page to image at 150 DPI
    pix = page.get_pixmap(dpi=150)
    pix_path = os.path.join(audit_img_dir, f"page_{i+1}.png")
    pix.save(pix_path)

doc.close()
print("All pages rendered to", audit_img_dir)
