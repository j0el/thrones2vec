"""
Thrones2Vec — Word Vector Explorer
Flask backend with Word2Vec trained on the Game of Thrones corpus.
Uses gensim with OpenBLAS/Accelerate hardware acceleration (all CPU cores).
"""

import multiprocessing
import os
import re
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from gensim.models import Word2Vec
import numpy as np
import nltk

app = Flask(__name__, static_folder="static")
CORS(app)

# Global state
model: Word2Vec | None = None
training_status: dict = {"state": "idle", "progress": 0, "message": "", "vocab_size": 0}
training_lock = threading.Lock()

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "got_word2vec.model"
CORPUS_FILES = [BASE_DIR / f"got{i}.txt" for i in range(1, 6)]


def _ensure_nltk() -> None:
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def load_and_clean_corpus(
    paths: list[Path],
    status_cb=None,
) -> list[list[str]]:
    """Tokenise all GoT books into clean sentence lists."""
    from nltk.tokenize import sent_tokenize, word_tokenize

    _ensure_nltk()
    sentences: list[list[str]] = []
    for i, path in enumerate(paths):
        if status_cb:
            status_cb(f"Reading Book {i + 1} of {len(paths)}…", 10 + i * 15)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"[^a-zA-Z\s\.\!\?]", " ", text)
        text = re.sub(r"\s+", " ", text)
        for sent in sent_tokenize(text):
            tokens = [
                w.lower()
                for w in word_tokenize(sent)
                if w.isalpha() and len(w) > 1
            ]
            if len(tokens) > 3:
                sentences.append(tokens)
    return sentences


def _train_thread(
    vector_size: int = 150,
    window: int = 8,
    min_count: int = 5,
    sg: int = 1,
    negative: int = 15,
    epochs: int = 10,
) -> None:
    global model, training_status

    def update(msg: str, pct: int) -> None:
        with training_lock:
            training_status.update(message=msg, progress=pct)

    try:
        with training_lock:
            training_status = {
                "state": "training",
                "progress": 5,
                "message": "Loading corpus…",
                "vocab_size": 0,
            }

        sentences = load_and_clean_corpus(CORPUS_FILES, update)
        update(f"Corpus ready: {len(sentences):,} sentences. Building vocab…", 80)

        cores = multiprocessing.cpu_count()
        new_model = Word2Vec(
            sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=cores,
            sg=sg,
            negative=negative,
            epochs=epochs,
            seed=42,
        )
        new_model.save(str(MODEL_PATH))
        model = new_model
        vocab_size = len(new_model.wv.key_to_index)

        with training_lock:
            training_status = {
                "state": "ready",
                "progress": 100,
                "message": f"Model trained! {vocab_size:,} words learned.",
                "vocab_size": vocab_size,
            }
    except Exception as exc:
        with training_lock:
            training_status = {
                "state": "error",
                "progress": 0,
                "message": str(exc),
                "vocab_size": 0,
            }


def init_model() -> None:
    global model, training_status
    if MODEL_PATH.exists():
        model = Word2Vec.load(str(MODEL_PATH))
        vs = len(model.wv.key_to_index)
        training_status = {
            "state": "ready",
            "progress": 100,
            "message": f"Pre-trained model loaded — {vs:,} words.",
            "vocab_size": vs,
        }
    else:
        training_status = {
            "state": "idle",
            "progress": 0,
            "message": "No model found. Train one first (python train_model.py).",
            "vocab_size": 0,
        }


# ── API ───────────────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    with training_lock:
        return jsonify(training_status)


@app.post("/api/train")
def train():
    with training_lock:
        if training_status["state"] == "training":
            return jsonify({"error": "Already training"}), 400
    params = request.get_json() or {}
    t = threading.Thread(target=_train_thread, kwargs=params, daemon=True)
    t.start()
    return jsonify({"status": "started"})


@app.post("/api/similar")
def similar():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    data = request.get_json()
    word = data.get("word", "").lower().strip()
    topn = int(data.get("topn", 10))
    try:
        results = model.wv.most_similar(word, topn=topn)
        return jsonify({"word": word, "results": [{"word": w, "score": float(s)} for w, s in results]})
    except KeyError:
        return jsonify({"error": f"'{word}' not in vocabulary"}), 404


@app.post("/api/analogy")
def analogy():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    data = request.get_json()
    positive = [w.lower().strip() for w in data.get("positive", []) if w.strip()]
    negative = [w.lower().strip() for w in data.get("negative", []) if w.strip()]
    topn = int(data.get("topn", 10))
    try:
        results = model.wv.most_similar(positive=positive, negative=negative, topn=topn)
        return jsonify({"results": [{"word": w, "score": float(s)} for w, s in results]})
    except KeyError as exc:
        return jsonify({"error": f"Word not in vocabulary: {exc}"}), 404


@app.post("/api/similarity")
def similarity():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    data = request.get_json()
    w1 = data.get("word1", "").lower().strip()
    w2 = data.get("word2", "").lower().strip()
    try:
        return jsonify({"word1": w1, "word2": w2, "similarity": float(model.wv.similarity(w1, w2))})
    except KeyError as exc:
        return jsonify({"error": f"Word not in vocabulary: {exc}"}), 404


@app.post("/api/doesnt_match")
def doesnt_match():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    words = [w.lower().strip() for w in request.get_json().get("words", []) if w.strip()]
    try:
        return jsonify({"words": words, "odd_one_out": model.wv.doesnt_match(words)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/cluster")
def cluster():
    """t-SNE 2D projection for visualization."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 400
    from sklearn.manifold import TSNE

    data = request.get_json()
    words = [w.lower().strip() for w in data.get("words", []) if w.strip()]
    if not words:
        words = [w for w in model.wv.key_to_index if w.isalpha() and len(w) > 2][:200]

    valid = [w for w in words if w in model.wv.key_to_index]
    if len(valid) < 4:
        return jsonify({"error": "Need at least 4 valid words"}), 400

    vectors = np.array([model.wv[w] for w in valid])
    perplexity = min(30, len(valid) - 1)
    coords = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=500).fit_transform(vectors)
    return jsonify({"points": [
        {"word": w, "x": float(coords[i, 0]), "y": float(coords[i, 1])}
        for i, w in enumerate(valid)
    ]})


@app.get("/api/vocab")
def vocab():
    if model is None:
        return jsonify({"words": []})
    limit = int(request.args.get("limit", 500))
    words = [w for w in model.wv.key_to_index if w.isalpha() and len(w) > 2][:limit]
    return jsonify({"words": words, "total": len(model.wv.key_to_index)})


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    print("🐉  Thrones2Vec starting…")
    init_model()
    print(f"    {training_status['message']}")
    print("    Open http://localhost:5000")
    app.run(debug=False, port=5000, host="0.0.0.0")
