"""
download_corpus.py — Fetch the five GoT book text files.
Run once: uv run download_corpus.py
"""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/llSourcell/word_vectors_game_of_thrones-LIVE/master/data"

for i in range(1, 6):
    dest = Path(f"got{i}.txt")
    if dest.exists():
        print(f"  ✓  got{i}.txt already present")
        continue
    url = f"{BASE}/got{i}.txt"
    print(f"  ↓  Downloading got{i}.txt…", end="", flush=True)
    urllib.request.urlretrieve(url, dest)
    print(f" {dest.stat().st_size // 1024} KB")

print("\nCorpus ready. Now run:  uv run train_model.py")
