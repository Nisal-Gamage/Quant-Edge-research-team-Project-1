"""
Detailed report content and metadata audit.
"""

import os
import pymupdf

pdf_path = os.path.join("report", "Quant_Edge_1.0_Final_Report.pdf")
doc = pymupdf.open(pdf_path)

full_pdf_text = ""
for i, page in enumerate(doc):
    full_pdf_text += f"\n--- PAGE {i+1} ---\n" + page.get_text()

with open("FINAL_REPORT.md", "r", encoding="utf-8") as f:
    md_text = f.read()

issues = []

# Audit Checks

# A. Cover / identity
if "Trivia Titans" not in full_pdf_text:
    issues.append(("CRITICAL", "A. Cover/Identity", "Team name 'Trivia Titans' is missing in current PDF."))
if "University of Ruhuna" not in full_pdf_text:
    issues.append(("CRITICAL", "A. Cover/Identity", "University name 'University of Ruhuna' is missing in current PDF."))
if "SAIFA-2026-9959521B" not in full_pdf_text:
    issues.append(("HIGH", "A. Cover/Identity", "Tracking code 'SAIFA-2026-9959521B' is missing in current PDF."))
if "Round 1" not in full_pdf_text:
    issues.append(("MEDIUM", "A. Cover/Identity", "'Round 1 — Initial Screening Challenge' label is missing."))

# B. Page count
page_count = len(doc)
print(f"Current PDF page count: {page_count}")
# Competition rule: PDF maximum 10 pages INCLUDING figures and tables. Cover page and references are excluded.

# C. Research question
official_rq = "Does tail dependence change with the investment horizon, and what does ignoring this do to a portfolio's measured risk?"
if "Does tail dependence change with the investment horizon" not in full_pdf_text:
    issues.append(("HIGH", "C. Research Question", f"Exact official challenge question missing: '{official_rq}'"))

# D. CSE universe
if "liquid, dominant" in full_pdf_text:
    issues.append(("HIGH", "D. CSE Universe", "Contains unsupported wording 'liquid, dominant equities' implying liquidity screening."))

# E. Data period (2017-2026, 2,262 sessions)
if "2,262" not in full_pdf_text:
    issues.append(("MEDIUM", "E. Data Period", "2,262 trading sessions not clearly cited."))

# F. Corporate actions
if "total-return" in full_pdf_text.lower():
    issues.append(("LOW", "F. Corporate Actions", "Check for any unsupported claim of total-return adjustment."))

# G. Wavelet terminology
if "causal Haar multiscale decomposition (MODWT-style)" not in full_pdf_text:
    issues.append(("MEDIUM", "G. Wavelet Terminology", "Needs precise description: 'causal Haar multiscale decomposition (MODWT-style)' rather than generic MODWT."))

# H. GARCH methodology: distinction of DoF
if "marginal GARCH degrees of freedom" not in full_pdf_text:
    issues.append(("MEDIUM", "H. GARCH Methodology", "Marginal vs copula degrees of freedom distinction needs emphasis."))

# J. Tail-dependence testing at 32 days
if "32 days" in full_pdf_text:
    # Check if 32-day is claimed significant
    pass

# L. sqrt(h) analysis: h * ES1 vs sqrt(h) * ES1
if "h \\times ES" in full_pdf_text or "h \\cdot ES" in full_pdf_text:
    issues.append(("CRITICAL", "L. Sqrt(h) Analysis", "Found 'h * ES' instead of 'sqrt(h) * ES'."))

# M. OOS backtesting: Student-t overclaim
if "Student-t Copula ranks #1 overall" in full_pdf_text or "Student-t is the overall best model" in full_pdf_text:
    issues.append(("CRITICAL", "M. OOS Backtesting", "Overclaim that Student-t is best overall (Historical Simulation is #1)."))

# N. Regime analysis: causality overclaim
if "causes" in full_pdf_text.lower() and "regime" in full_pdf_text.lower():
    pass

# Overclaiming phrases
overclaims = [
    ("Gaussian models may suffice", "Replace with 'The incremental advantage of the Student-t specification is smaller in calm regimes...'"),
    ("essential to prevent insolvency", "Replace with 'important for avoiding material understatement of extreme portfolio losses.'"),
]
for oc, fix in overclaims:
    if oc in full_pdf_text:
        issues.append(("HIGH", "Terminology Overclaim", f"Found overclaim phrase '{oc}'. {fix}"))

# O. Actionable Recommendation box
if "Actionable Recommendation" not in full_pdf_text:
    issues.append(("CRITICAL", "O. Recommendation", "Single clearly labelled 'Actionable Recommendation' box required by challenge is missing."))

for severity, cat, desc in issues:
    print(f"[{severity}] {cat}: {desc}")

doc.close()
