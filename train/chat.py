"""Fetch real chat messages (WildChat-1M, ODC-BY) as ordinary text -> data/chat.txt. They are not part of this project's files. usage: chat.py"""
import random, re, urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/datasets/allenai/WildChat-1M/resolve/main/data/train-00000-of-00014.parquet"

if __name__ == "__main__":
    file = ROOT / "data/chat.parquet"; urllib.request.urlretrieve(URL, file); out, seen = [], set()
    for b in pq.ParquetFile(file).iter_batches(batch_size=4000, columns=["conversation", "language", "toxic"]):
        for r in b.to_pylist():
            if r["language"] != "English" or r["toxic"]: continue
            for t in (m["content"].strip() for m in r["conversation"] if m["role"] == "user"):
                if "\n\n" in t or not 3 <= len(t.split()) <= 60 or not t.isascii(): continue
                t = re.sub(r"\s+", " ", t); k = t.lower()[:60]
                if k not in seen: seen.add(k); out.append(t)
    random.Random(0).shuffle(out); (ROOT / "data/chat.txt").write_text("\n".join(out)); file.unlink(); print(len(out), "messages")
