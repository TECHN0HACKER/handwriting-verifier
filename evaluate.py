"""Evaluate pair verification on a writer-disjoint validation or test split."""
from __future__ import annotations
import argparse, csv, random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score, brier_score_loss
from dataset import preprocess_image
from model import SiameseWriterModel


def load_rows(index, split):
    with open(index, newline="", encoding="utf-8") as f: rows = [r for r in csv.DictReader(f) if r["split"] == split]
    by = {}
    for r in rows: by.setdefault(r["writer_id"], []).append(r)
    return by


def make_pairs(by_writer, n_pairs, seed):
    rng = random.Random(seed); writers = sorted(by_writer)
    multi = [w for w in writers if len(by_writer[w]) >= 2]
    if len(writers) < 2 or not multi: raise ValueError("Not enough writers/images to construct pairs")
    pairs = []
    for i in range(n_pairs):
        if i % 2 == 0:
            w = rng.choice(multi); a = rng.choice(by_writer[w]); opts = [r for r in by_writer[w] if r["word_id"] != a["word_id"] and (r["form_id"] != a["form_id"] or r["line_id"] != a["line_id"])]
            if not opts: opts = [r for r in by_writer[w] if r["word_id"] != a["word_id"]]
            if not opts: continue
            b = rng.choice(opts); y = 1
        else:
            w1, w2 = rng.sample(writers, 2); a = rng.choice(by_writer[w1]); b = rng.choice(by_writer[w2]); y = 0
            if rng.random() < .5:
                matches = [r for r in by_writer[w2] if r["transcription"].casefold() == a["transcription"].casefold()]
                if matches: b = rng.choice(matches)
        pairs.append((a,b,y))
    return pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--index", default="metadata_index.csv"); ap.add_argument("--checkpoint", default="runs/handwriting/best.pt")
    ap.add_argument("--split", choices=["val","test"], default="test"); ap.add_argument("--pairs", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--output", default=None)
    args = ap.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SiameseWriterModel(ckpt.get("embedding_dim",256)).to(device); model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    pairs = make_pairs(load_rows(args.index,args.split), args.pairs, args.seed)
    scores, labels, metadata = [], [], []
    with torch.no_grad():
        for start in range(0,len(pairs),args.batch_size):
            chunk = pairs[start:start+args.batch_size]
            xa = torch.stack([preprocess_image(a["image_path"],a.get("line_threshold")) for a,b,y in chunk]).to(device)
            xb = torch.stack([preprocess_image(b["image_path"],b.get("line_threshold")) for a,b,y in chunk]).to(device)
            logits = model(xa,xb).cpu().numpy().tolist(); scores.extend(logits); labels.extend(y for a,b,y in chunk)
            metadata.extend((a,b,y) for a,b,y in chunk)
    labels_a, scores_a = np.asarray(labels), np.asarray(scores)
    auc = roc_auc_score(labels_a,scores_a); fpr,tpr,thresholds = roc_curve(labels_a,scores_a)
    fnr = 1-tpr; eer_i = int(np.nanargmin(np.abs(fpr-fnr))); eer = float((fpr[eer_i]+fnr[eer_i])/2); eer_threshold=float(thresholds[eer_i])
    pred = (scores_a >= eer_threshold).astype(int); cm = confusion_matrix(labels_a,pred,labels=[0,1])
    output = Path(args.output or f"{args.split}_scores.csv"); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["score","label","word_id_a","word_id_b","writer_a","writer_b","form_a","form_b","text_a","text_b"])
        for score,(a,b,y) in zip(scores,metadata): w.writerow([score,y,a["word_id"],b["word_id"],a["writer_id"],b["writer_id"],a["form_id"],b["form_id"],a["transcription"],b["transcription"]])
    print(f"split={args.split} pairs={len(labels_a)} ROC-AUC={auc:.4f} EER={eer:.4f} EER-threshold={eer_threshold:.4f}")
    print(f"Confusion matrix [[TN,FP],[FN,TP]] at EER threshold:\n{cm}\nScores saved to {output}")

if __name__ == "__main__": main()
