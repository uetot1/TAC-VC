"""CLI entry preserving the standalone tracker module's import directory."""
from pathlib import Path
import runpy
import sys

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/'track.py'),run_name='__main__')
