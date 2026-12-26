"""Dataset loading, preprocessing, and writer-aware positive/negative pair sampling."""
from __future__ import annotations
import csv, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

IMAGE_HEIGHT, IMAGE_WIDTH = 64, 256


def preprocess_image(path: str | Path, threshold: str | int | None = None) -> torch.Tensor:
    """Return float tensor [1,64,256], 0=background and larger values=ink."""
    with Image.open(path) as im:
        im = im.convert("L")
        arr = np.asarray(im, dtype=np.uint8).copy()
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Invalid grayscale image: {path}")
    try: t = int(threshold) if threshold not in (None, "") else 175
    except (TypeError, ValueError): t = 175
    cutoff = min(230, t + 45)
    # Invert while clamping paper-gray and the artificial rectangular component edges.
    ink = 255 - arr
    ink[arr >= cutoff] = 0
    h, w = ink.shape
    scale = min(1.0, IMAGE_HEIGHT / h, IMAGE_WIDTH / w)  # never enlarge or distort
    if scale < 1.0:
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = Image.fromarray(ink).resize((nw, nh), Image.Resampling.BILINEAR)
        ink = np.asarray(resized, dtype=np.uint8)
        h, w = ink.shape
    canvas = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    canvas[:h, :w] = ink.astype(np.float32) / 255.0
    return torch.from_numpy(canvas).unsqueeze(0)


class WordImageDataset(Dataset):
    def __init__(self, index_csv: str | Path, split: str | None = None):
        with open(index_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if split is not None:
            rows = [r for r in rows if r["split"] == split]
        if not rows: raise ValueError(f"No records for split={split!r} in {index_csv}")
        self.rows = rows
        all_writers = sorted({r["writer_id"] for r in rows})
        self.writer_to_label = {w: i for i, w in enumerate(all_writers)}
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        image = preprocess_image(r["image_path"], r.get("line_threshold"))
        return {"image": image, "word_id": r["word_id"], "image_path": r["image_path"],
                "writer_id": r["writer_id"], "writer_label": self.writer_to_label[r["writer_id"]],
                "form_id": r["form_id"], "line_id": r["line_id"], "prompt_id": r.get("prompt_id", ""),
                "transcription": r.get("transcription", ""), "seg_status": r.get("seg_status", ""),
                "orig_size": (int(r.get("orig_width", 0)), int(r.get("orig_height", 0)))}


class PairDataset(Dataset):
    """Samples balanced binary pairs on demand; label 1=same writer, 0=different writer."""
    def __init__(self, index_csv: str | Path, split: str, pairs_per_epoch: int = 30000, seed: int = 42):
        with open(index_csv, newline="", encoding="utf-8") as f: rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.by_writer = defaultdict(list)
        for r in rows: self.by_writer[r["writer_id"]].append(r)
        self.writers = sorted(w for w, rs in self.by_writer.items() if len(rs) >= 2)
        self.all_writers = sorted(self.by_writer)
        if len(self.all_writers) < 2: raise ValueError(f"Need at least 2 writers in split {split}")
        if not self.writers: raise ValueError(f"No writer has >=2 usable images in split {split}")
        self.pairs_per_epoch, self.rng = pairs_per_epoch, random.Random(seed)
    def __len__(self): return self.pairs_per_epoch
    def _positive(self, writer):
        samples = self.by_writer[writer]
        a = self.rng.choice(samples)
        candidates = [r for r in samples if r["word_id"] != a["word_id"] and
                      (r["form_id"] != a["form_id"] or r["line_id"] != a["line_id"])]
        if not candidates: candidates = [r for r in samples if r["word_id"] != a["word_id"]]
        return a, self.rng.choice(candidates)
    def __getitem__(self, idx):
        positive = (idx % 2 == 0)
        if positive:
            w = self.rng.choice(self.writers); a, b = self._positive(w); label = 1.0
        else:
            w1, w2 = self.rng.sample(self.all_writers, 2)
            a = self.rng.choice(self.by_writer[w1]); b = self.rng.choice(self.by_writer[w2]); label = 0.0
            # Prefer lexical hard negatives when the split contains a matching transcription.
            if self.rng.random() < 0.35:
                words = {r["transcription"].casefold() for r in self.by_writer[w1]}
                matches = [r for r in self.by_writer[w2] if r["transcription"].casefold() in words]
                if matches:
                    b = self.rng.choice(matches)
                    a = self.rng.choice([r for r in self.by_writer[w1] if r["transcription"].casefold() == b["transcription"].casefold()])
        return {"image_a": preprocess_image(a["image_path"], a.get("line_threshold")),
                "image_b": preprocess_image(b["image_path"], b.get("line_threshold")),
                "label": torch.tensor(label, dtype=torch.float32), "writer_a": a["writer_id"], "writer_b": b["writer_id"]}
