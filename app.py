"""MoodMate API - lightweight backend.

Runtime deps: flask, flask-cors, gunicorn, numpy, onnxruntime (no torch/pandas).

Artifacts (built by scripts/build_artifacts.py):
    model.onnx  - quantized ONNX emotion classifier
    vocab.json  - token -> id vocabulary
    data.json   - songs, similarity matrix, song indices

Heavy objects are loaded lazily on the first request (not at worker startup),
so gunicorn workers boot fast and only load what they need.
"""
import json
import os
import random
import re
from collections import deque
from datetime import datetime
from threading import Lock

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.onnx")
VOCAB_PATH = os.path.join(BASE_DIR, "vocab.json")
DATA_PATH = os.path.join(BASE_DIR, "data.json")

MAX_LENGTH = 60

LABEL_TO_EMOTION_MAP = {
    0: "sadness", 1: "joy", 2: "love",
    3: "anger", 4: "fear", 5: "surprise",
}
EMOTION_MAP = {
    "sadness": "Sad", "joy": "Happy", "love": "Happy",
    "anger": "Motivated", "fear": "Sad", "surprise": "Relaxed",
}

# Lazy-loaded global state: nothing heavy is loaded at import time.
_STATE = {"lock": Lock(), "loaded": False, "session": None, "vocab": None, "data": None}

# Store recent moods in memory (limited to last 50).
RECENT_MOODS = deque(maxlen=50)


def _load_state():
    """Load model + data once, on first use. Thread-safe."""
    with _STATE["lock"]:
        if _STATE["loaded"]:
            return
        missing = [p for p in (MODEL_PATH, VOCAB_PATH, DATA_PATH) if not os.path.exists(p)]
        if missing:
            raise RuntimeError(f"Missing required artifacts: {missing}. Run scripts/build_artifacts.py first.")
        import onnxruntime as ort  # imported lazily to keep worker startup light

        _STATE["session"] = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        with open(VOCAB_PATH, "r") as f:
            _STATE["vocab"] = json.load(f)
        with open(DATA_PATH, "r") as f:
            _STATE["data"] = json.load(f)
        _STATE["loaded"] = True


# --- Preprocessing (identical to training) ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_to_sequence(text, vocab):
    return [vocab.get(word, 1) for word in text.split()]


def pad_sequence(seq, max_len):
    if len(seq) > max_len:
        return seq[:max_len]
    return seq + [0] * (max_len - len(seq))


# --- Prediction ---
def predict_emotion(text):
    _load_state()
    cleaned = clean_text(text)
    seq = pad_sequence(text_to_sequence(cleaned, _STATE["vocab"]), MAX_LENGTH)
    input_ids = np.array([seq], dtype=np.int64)
    logits = _STATE["session"].run(
        None, {_STATE["session"].get_inputs()[0].name: input_ids}
    )[0]
    predicted_index = int(np.argmax(logits[0]))
    return LABEL_TO_EMOTION_MAP.get(predicted_index, "joy")


# --- Recommendation ---
def get_seed_song(sentiment):
    songs = _STATE["data"]["sentiment_songs"].get(sentiment) or []
    return random.choice(songs)["name"] if songs else None


def get_model_recommendations(seed_song, num=5):
    data = _STATE["data"]
    idx = data["song_indices"].get(seed_song)
    if idx is None:
        return []
    sim_scores = sorted(enumerate(data["sim_matrix"][idx]), key=lambda x: x[1], reverse=True)[1 : num + 1]
    songs = data["songs"]
    return [{"name": songs[i]["name"], "artist": songs[i]["artist"]} for i, _ in sim_scores]


def get_fallback_songs(sentiment, num=5):
    songs = _STATE["data"]["sentiment_songs"].get(sentiment) or []
    if not songs:
        return []
    sample = random.sample(songs, min(num, len(songs)))
    return [{"name": s["name"], "artist": s["artist"]} for s in sample]


def format_timestamp():
    return datetime.now().strftime("%B %d, %Y at %I:%M %p")


# --- Flask app ---
app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return jsonify({
        "service": "MoodMate API",
        "status": "running",
        "endpoints": ["/recommend", "/recent_moods", "/clear_recent"],
    })


@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        data = request.json
        if "text" not in data:
            return jsonify({"error": "No text provided."}), 400
        text = data["text"]
        if not text:
            return jsonify({"error": "Text cannot be empty."}), 400

        _load_state()

        predicted_emotion_label = predict_emotion(text)
        mapped_sentiment_label = EMOTION_MAP.get(predicted_emotion_label, "Happy")

        seed_song_name = get_seed_song(mapped_sentiment_label)
        recommendations = []
        if seed_song_name:
            recommendations = get_model_recommendations(seed_song_name, num=5)
            if not recommendations:
                recommendations = get_fallback_songs(mapped_sentiment_label, num=5)
        else:
            recommendations = get_fallback_songs(mapped_sentiment_label, num=5)

        RECENT_MOODS.appendleft({
            "text": text,
            "emotion": predicted_emotion_label.capitalize(),
            "timestamp": format_timestamp(),
            "song_count": len(recommendations),
        })

        return jsonify({
            "emotion": predicted_emotion_label.capitalize(),
            "songs": recommendations,
            "mapped_sentiment": mapped_sentiment_label,
            "seed_song": seed_song_name,
        })
    except Exception as e:
        print(f"An error occurred during /recommend: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500


@app.route("/recent_moods", methods=["GET"])
def recent_moods():
    try:
        return jsonify({"moods": list(RECENT_MOODS)})
    except Exception as e:
        print(f"Error retrieving recent moods: {e}")
        return jsonify({"error": "Failed to retrieve recent moods"}), 500


@app.route("/clear_recent", methods=["POST"])
def clear_recent():
    try:
        RECENT_MOODS.clear()
        return jsonify({"success": True, "message": "Recent moods cleared"})
    except Exception as e:
        print(f"Error clearing recent moods: {e}")
        return jsonify({"error": "Failed to clear recent moods"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port)
