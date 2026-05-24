"""
train_model.py — Train Word2Vec on the Game of Thrones corpus.

Uses all CPU cores + OpenBLAS / Apple Accelerate framework automatically.
On Apple Silicon: ARM64-native gensim Cython extensions + numpy Accelerate.

Usage:
    uv run train_model.py                        # defaults
    uv run train_model.py --dim 200 --epochs 20
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import time
from pathlib import Path

import nltk
from gensim.models import Word2Vec
from nltk.tokenize import sent_tokenize, word_tokenize

for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

BASE_DIR = Path(__file__).parent
CORPUS_FILES = [BASE_DIR / f"got{i}.txt" for i in range(1, 6)]
MODEL_PATH = BASE_DIR / "got_word2vec.model"


def load_corpus(paths: list[Path]) -> list[list[str]]:
    sentences: list[list[str]] = []
    for i, path in enumerate(paths, 1):
        if not path.exists():
            print(f"  ⚠  Book {i} not found: {path}")
            continue
        print(f"  📖  Book {i}…", end="", flush=True)
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"[^a-zA-Z\s\.\!\?]", " ", text)
        text = re.sub(r"\s+", " ", text)
        book = []
        for sent in sent_tokenize(text):
            toks = [w.lower() for w in word_tokenize(sent) if w.isalpha() and len(w) > 1]
            if len(toks) > 3:
                book.append(toks)
        sentences.extend(book)
        print(f" {len(book):,} sentences")
    return sentences


def train(
    vector_size: int = 150,
    window: int = 8,
    min_count: int = 5,
    sg: int = 1,
    negative: int = 15,
    epochs: int = 10,
    output: Path = MODEL_PATH,
) -> Word2Vec:
    cores = multiprocessing.cpu_count()
    algo = "Skip-gram" if sg else "CBOW"

    print(f"\n🐉  Thrones2Vec — Training")
    print(f"{'─' * 48}")
    print(f"  Hardware  : {cores} CPU cores  (OpenBLAS / Accelerate)")
    print(f"  Algorithm : {algo}")
    print(f"  Dimensions: {vector_size}   Window: {window}")
    print(f"  Min count : {min_count}      Epochs: {epochs}")
    print(f"{'─' * 48}\n")

    print("Loading corpus…")
    t0 = time.perf_counter()
    sentences = load_corpus(CORPUS_FILES)
    if not sentences:
        raise SystemExit("❌  No corpus found. Add got1.txt–got5.txt to the project root.")
    print(f"\n✅  {len(sentences):,} sentences loaded in {time.perf_counter() - t0:.1f}s\n")

    print("Training…")
    t1 = time.perf_counter()
    model = Word2Vec(
        sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=cores,
        sg=sg,
        hs=0,
        negative=negative,
        epochs=epochs,
        seed=42,
        compute_loss=True,
    )
    elapsed = time.perf_counter() - t1
    vocab = len(model.wv.key_to_index)
    print(f"\n✅  Done in {elapsed:.1f}s — {vocab:,} words in vocabulary\n")

    print("🔮  Quick checks:")
    wv = model.wv
    for word in ("dragon", "stark", "winter", "lannister"):
        try:
            top = wv.most_similar(word, topn=4)
            print(f"  {word:14} → {', '.join(f'{w}({s:.2f})' for w,s in top)}")
        except KeyError:
            print(f"  {word:14} → not in vocabulary")
    try:
        r = wv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
        print(f"  king−man+woman → {', '.join(w for w,_ in r)}")
    except KeyError:
        pass

    model.save(str(output))
    print(f"\n💾  Saved → {output}")
    print("   Run  uv run app.py  to launch the GUI.\n")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Thrones2Vec Word2Vec model")
    p.add_argument("--dim",       type=int, default=150,  help="Vector dimensions (default: 150)")
    p.add_argument("--window",    type=int, default=8,    help="Context window (default: 8)")
    p.add_argument("--min-count", type=int, default=5,    help="Min word frequency (default: 5)")
    p.add_argument("--epochs",    type=int, default=10,   help="Training epochs (default: 10)")
    p.add_argument("--negative",  type=int, default=15,   help="Negative samples (default: 15)")
    p.add_argument("--cbow", action="store_true",         help="Use CBOW instead of Skip-gram")
    p.add_argument("--output", type=Path, default=MODEL_PATH)
    args = p.parse_args()

    train(
        vector_size=args.dim,
        window=args.window,
        min_count=args.min_count,
        sg=0 if args.cbow else 1,
        negative=args.negative,
        epochs=args.epochs,
        output=args.output,
    )
