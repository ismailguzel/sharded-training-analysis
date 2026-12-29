"""Compatibility entry point for the previous repository layout."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[0] / "truba/analysis/analyze.py"), run_name="__main__")
