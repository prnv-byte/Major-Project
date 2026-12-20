"""Download the two public datasets into model/data/<domain>/.

Run from the project root:  python model/download_data.py
If a download fails, place the files manually (see the printed paths).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GERMAN_URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def main() -> None:
    fin = ROOT / "model/data/financial/german.data"
    med = ROOT / "model/data/medical/pima-indians-diabetes.csv"
    try:
        with zipfile.ZipFile(io.BytesIO(fetch(GERMAN_URL))) as zf:
            fin.write_bytes(zf.read("german.data"))
        print(f"OK  {fin}")
    except Exception as exc:  # network or archive problem: tell the user, do not hide it
        print(f"FAILED German Credit ({exc}). Download german.data from UCI and place it at {fin}")
    try:
        med.write_bytes(fetch(PIMA_URL))
        print(f"OK  {med}")
    except Exception as exc:
        print(f"FAILED Pima ({exc}). Place a Pima CSV (9 columns) at {med}")
    print("Before relying on these files, confirm each dataset's version and licence and note it in Memory.md.")


if __name__ == "__main__":
    main()
