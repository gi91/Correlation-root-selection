"""Download the November 2026 FRED-MD release from the Federal Reserve Bank of St. Louis and check its SHA-256 hash.

Usage: python code/fetch_fredmd.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fredmd import fetch  # noqa: E402

if __name__ == "__main__":
    fetch()
