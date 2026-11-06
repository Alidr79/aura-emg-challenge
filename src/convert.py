"""Convert raw competition .xlsx files to parquet for fast loading.

Usage: python -I src/convert.py
Output: data/processed/{train,test}.parquet with a `file_id` column.
"""
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"


def file_num(p: Path) -> int:
    return int(re.search(r"_(\d+)\.xlsx$", p.name).group(1))


def convert(split: str) -> pd.DataFrame:
    parts = []
    for p in sorted((RAW / split).glob("*.xlsx"), key=file_num):
        df = pd.read_excel(p, engine="calamine")
        df.insert(0, "file_id", file_num(p))
        parts.append(df)
        print(f"{split}/{p.name}: {df.shape}")
    df = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{split}.parquet", index=False)
    return df


if __name__ == "__main__":
    for s in ("train", "test"):
        convert(s)
