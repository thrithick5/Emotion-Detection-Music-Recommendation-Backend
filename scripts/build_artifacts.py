"""Build lightweight artifacts for the MoodMate backend.

Run locally once (needs torch, pandas, numpy, onnx, onnxruntime):
    python scripts/build_artifacts.py

Produces in backend/:
    model.onnx   - quantized ONNX model (inference only, no torch needed)
    vocab.json   - token -> id vocabulary
    data.json    - songs + similarity matrix + song indices (no pandas/numpy needed)

Source inputs:
    <repo root>/preprocessed_test.csv          (training data)
    backend/cleaned_music_sentiment_dataset.csv
    backend/new_dataset_similarity_matrix_tags.npy
    backend/new_dataset_song_indices_tags.pkl
"""
import json
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, random_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)

TRAIN_CSV = os.path.join(ROOT_DIR, "preprocessed_test.csv")
OUT_PTH = os.path.join(BASE_DIR, "emotion_detection_small.pth")
OUT_ONNX = os.path.join(BASE_DIR, "model.onnx")
OUT_ONNX_FP32 = os.path.join(BASE_DIR, "model_fp32.onnx")
OUT_VOCAB = os.path.join(BASE_DIR, "vocab.json")
OUT_DATA = os.path.join(BASE_DIR, "data.json")

# --- Hyperparameters (smaller model) ---
VOCAB_MIN_FREQ = 3
MAX_LEN = 60
EMBEDDING_DIM = int(os.environ.get("EMB", 128))
HIDDEN_DIM = int(os.environ.get("HID", 192))
NUM_CLASSES = 6
NUM_LAYERS = int(os.environ.get("LAYERS", 2))
DROPOUT_PROB = float(os.environ.get("DROPOUT", 0.5))
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 60
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 2
LR_FACTOR = 0.5

DEVICE = torch.device("cpu")

LABEL_TO_EMOTION = {
    0: "sadness", 1: "joy", 2: "love",
    3: "anger", 4: "fear", 5: "surprise",
}


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vocab(texts, min_freq):
    counts = Counter()
    for t in texts:
        counts.update(t.split())
    words = [w for w, c in counts.items() if c >= min_freq]
    vocab = {"<pad>": 0, "<unk>": 1}
    for i, w in enumerate(words):
        vocab[w] = i + 2
    return vocab


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts, self.labels, self.vocab, self.max_len = texts, labels, vocab, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        seq = [self.vocab.get(w, 1) for w in self.texts[idx].split()]
        seq = seq[: self.max_len] + [0] * max(0, self.max_len - len(seq))
        return torch.tensor(seq, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class EmotionModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, num_layers, dropout_prob):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout_prob if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        hidden = self.lstm(self.embedding(x))[1][0]
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(hidden))


def train(seed=1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    df = pd.read_csv(TRAIN_CSV)
    df = df.rename(columns={"comment": "text", "emotion": "label"}, errors="ignore")
    df["text"] = df["text"].apply(clean_text)
    vocab = build_vocab(df["text"], VOCAB_MIN_FREQ)

    dataset = TextDataset(df["text"].values, df["label"].values, vocab, MAX_LEN)
    n = len(dataset)
    test_size = int(n * TEST_SPLIT)
    generator = torch.Generator().manual_seed(42)
    train_val, test = random_split(dataset, [n - test_size, test_size], generator=generator)
    val_size = int(len(train_val) * VAL_SPLIT)
    train_set, val_set = random_split(
        train_val, [len(train_val) - val_size, val_size], generator=torch.Generator().manual_seed(43)
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    model = EmotionModel(len(vocab), EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES, NUM_LAYERS, DROPOUT_PROB).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params:,}")

    best_val = float("inf")
    patience = 0
    start = time.time()
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tloss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tloss += loss.item()
        model.eval()
        vloss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb)
                vloss += criterion(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
        vloss /= len(val_loader)
        acc = 100 * correct / len(val_set)
        print(f"Epoch {epoch:02}/{NUM_EPOCHS} | train {tloss/len(train_loader):.4f} | val {vloss:.4f} | acc {acc:.2f}%")
        scheduler.step(vloss)
        if vloss < best_val:
            best_val, patience = vloss, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_classes": NUM_CLASSES,
                "num_layers": NUM_LAYERS,
                "dropout_prob": DROPOUT_PROB,
                "max_len": MAX_LEN,
            }, OUT_PTH)
        else:
            patience += 1
            if patience >= EARLY_STOPPING_PATIENCE:
                print("Early stopping.")
                break
    print(f"Trained in {(time.time()-start)/60:.2f} min")

    ckpt = torch.load(OUT_PTH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    correct = sum(
        (model(xb).argmax(1) == yb).sum().item()
        for xb, yb in test_loader
    )
    print(f"Test accuracy: {100*correct/len(test):.2f}%")
    return ckpt, model, best_val


def export_onnx(ckpt, model):
    model.eval()
    dummy = torch.zeros(1, MAX_LEN, dtype=torch.long)
    torch.onnx.export(
        model, dummy, OUT_ONNX_FP32,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    fp32_size = os.path.getsize(OUT_ONNX_FP32) / 1024 / 1024
    print(f"FP32 ONNX: {fp32_size:.2f} MB")

    def _cleanup_fp32():
        for path in (OUT_ONNX_FP32, OUT_ONNX_FP32 + ".data"):
            if os.path.exists(path):
                os.remove(path)

    # Try dynamic int8 quantization; fall back to fp32 if unsupported.
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(OUT_ONNX_FP32, OUT_ONNX, weight_type=QuantType.QInt8)
        if os.path.getsize(OUT_ONNX) < os.path.getsize(OUT_ONNX_FP32):
            _cleanup_fp32()
            print(f"Quantized ONNX: {os.path.getsize(OUT_ONNX)/1024/1024:.2f} MB")
            return
    except Exception as e:
        print(f"Quantization failed ({e}); keeping fp32.")
    os.replace(OUT_ONNX_FP32, OUT_ONNX)
    if os.path.exists(OUT_ONNX_FP32 + ".data"):
        os.remove(OUT_ONNX_FP32 + ".data")
    print(f"Using FP32 ONNX: {os.path.getsize(OUT_ONNX)/1024/1024:.2f} MB")


def build_data():
    music = pd.read_csv(os.path.join(BASE_DIR, "cleaned_music_sentiment_dataset.csv"))
    songs = []
    sentiment_songs = {}
    for _, row in music.iterrows():
        entry = {"name": str(row["Song_Name"]), "artist": str(row["Artist"])}
        songs.append(entry)
        sent = str(row["Sentiment_Label"])
        sentiment_songs.setdefault(sent, []).append(entry)

    sim_matrix = np.load(os.path.join(BASE_DIR, "new_dataset_similarity_matrix_tags.npy")).tolist()
    with open(os.path.join(BASE_DIR, "new_dataset_song_indices_tags.pkl"), "rb") as f:
        indices = pickle_load(f)
    song_indices = {str(k): int(v) for k, v in indices.items()}

    data = {
        "songs": songs,
        "sentiment_songs": sentiment_songs,
        "sim_matrix": sim_matrix,
        "song_indices": song_indices,
    }
    with open(OUT_DATA, "w") as f:
        json.dump(data, f)
    print(f"data.json: {os.path.getsize(OUT_DATA)/1024:.1f} KB ({len(songs)} songs)")


def pickle_load(f):
    import pickle
    return pickle.load(f)


def main():
    os.makedirs(BASE_DIR, exist_ok=True)
    # Train a few seeds, keep the checkpoint with the best validation loss.
    best_seed, best_ckpt, best_model, best_score = None, None, None, float("inf")
    for seed in (1, 2, 3):
        print(f"--- seed {seed} ---")
        ckpt, model, score = train(seed)
        if score < best_score:
            best_seed, best_ckpt, best_model, best_score = seed, ckpt, model, score
    print(f"Best seed: {best_seed} (val loss {best_score:.4f})")
    ckpt, model = best_ckpt, best_model
    with open(OUT_VOCAB, "w") as f:
        json.dump(ckpt["vocab"], f)
    print(f"vocab.json: {os.path.getsize(OUT_VOCAB)/1024:.1f} KB ({len(ckpt['vocab'])} tokens)")
    export_onnx(ckpt, model)
    build_data()
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
