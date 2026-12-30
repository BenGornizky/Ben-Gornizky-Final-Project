"""Build the submission ZIP: documents + code + results (no venv, node_modules, raw data, pickles)."""
import sys
import zipfile
from pathlib import Path

BASE = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE / "Ben_Gornizky_Thesis_Submission.zip"
DOCS = ["Final_Thesis", "Interim_Report_Draft", "Poster"]
EXT = {"Final_Thesis": [".docx", ".pdf"], "Interim_Report_Draft": [".docx", ".pdf"],
       "Defense_Presentation": [".pptx", ".pdf"], "Poster": [".pptx", ".pdf"]}
SKIP_DIRS = {".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".mypy_cache"}
SKIP_FILES = {"keep_awake.ps1", "ml_models_test.json", "build_deck.py", "deck.pptx", "make_zip.py", "export1.ps1"}
SKIP_EXT = {".pkl", ".log", ".pyc"}

files = []
for n in DOCS:
    for e in EXT[n]:
        files.append((BASE / f"{n}{e}", f"1_Documents/{n}{e}"))

def walk(src, arc):
    import os
    for root, dirs, names in os.walk(src):
        r = Path(root).relative_to(src)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (arc.endswith("project_code") and r == Path(".") and d == "data"))
        for nm in sorted(names):
            p = Path(root) / nm
            if nm in SKIP_FILES or p.suffix in SKIP_EXT or nm.startswith("~$"):
                continue
            files.append((p, f"{arc}/{(r / nm).as_posix()}"))

walk(BASE / "project_code", "2_Code/project_code")
walk(BASE / "analysis_scripts", "2_Code/analysis_scripts")
walk(BASE / "results", "3_Results")

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p, a in files:
        z.write(p, a)
print(len(files), "files", round(OUT.stat().st_size / 1e6, 1), "MB ->", OUT.name)
tops = {}
for _, a in files:
    k = "/".join(a.split("/")[:2])
    tops[k] = tops.get(k, 0) + 1
for k, v in sorted(tops.items()):
    print(f"  {k}: {v}")
