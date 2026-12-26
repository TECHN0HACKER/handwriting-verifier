"""Train the Siamese binary same-writer verifier."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import PairDataset
from model import SiameseWriterModel


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training); total, count = 0.0, 0
    for batch in loader:
        a, b, y = batch["image_a"].to(device), batch["image_b"].to(device), batch["label"].to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(a, b); loss = criterion(logits, y)
            if training: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        total += loss.item() * y.numel(); count += y.numel()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="metadata_index.csv"); ap.add_argument("--output-dir", default="runs/handwriting")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--train-pairs", type=int, default=30000); ap.add_argument("--val-pairs", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(); seed_everything(args.seed)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PairDataset(args.index, "train", args.train_pairs, args.seed)
    val_ds = PairDataset(args.index, "val", args.val_pairs, args.seed + 1)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    model = SiameseWriterModel(args.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    criterion = nn.BCEWithLogitsLoss(); best = float("inf"); history = []
    settings = vars(args) | {"device": str(device), "input_shape": [1, 64, 256], "embedding_dim": args.embedding_dim,
                            "objective": "BCEWithLogitsLoss on same-writer labels; logits, not probabilities"}
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for epoch in range(1, args.epochs + 1):
        start = time.time(); tr = run_epoch(model, train_dl, criterion, optimizer, device)
        va = run_epoch(model, val_dl, criterion, None, device); scheduler.step(va)
        row = {"epoch": epoch, "train_loss": tr, "val_loss": va, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time()-start}
        history.append(row); print(json.dumps(row))
        checkpoint = {"model_state_dict": model.state_dict(), "embedding_dim": args.embedding_dim,
                      "epoch": epoch, "val_loss": va, "seed": args.seed, "settings": settings}
        torch.save(checkpoint, out / "last.pt")
        if va < best:
            best = va; torch.save(checkpoint, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation pair loss: {best:.4f}; checkpoint: {out / 'best.pt'}")

if __name__ == "__main__": main()
