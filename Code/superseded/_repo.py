"""Resolve the repository root without hardcoded absolute paths.

Scripts do `from _repo import ROOT as _ROOT`. Override with the WILDFIRE_ROOT
environment variable if the data lives elsewhere. A root-marker search makes this
work whether the script lives in Code/ or Code/superseded/.
"""
import os
from pathlib import Path


def find_root(start=None):
    p = Path(start or __file__).resolve()
    for q in (p, *p.parents):
        if (q / "run_all.sh").exists() or (q / ".git").exists() or (q / "CITATION.cff").exists():
            return q
    return p.parents[1]


ROOT = Path(os.environ.get("WILDFIRE_ROOT", find_root(__file__)))
