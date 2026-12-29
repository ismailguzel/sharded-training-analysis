"""Run the combined MN5 and TRUBA analysis from a repository checkout."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[2] / "reproduction/replay.py"), run_name="__main__")
