"""Compare one or more reference word images with a questioned word image/set."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from dataset import preprocess_image
from model import SiameseWriterModel


def image_paths(items):
    paths=[]
    for item in items:
        p=Path(item)
        if p.is_dir(): paths.extend(sorted(x for x in p.iterdir() if x.suffix.lower()==".png"))
        else: paths.append(p)
    paths=[p for p in paths if p.is_file()]
    if not paths: raise ValueError("No readable image paths were supplied")
    return paths


def calibrated_probability(logit: float, calibration: dict | None) -> float:
    if calibration is None: return float(1/(1+__import__('math').exp(-max(-60,min(60,logit)))))
    z=calibration["slope"]*logit+calibration["intercept"]
    return float(1/(1+__import__('math').exp(-max(-60,min(60,z)))))


def compare(reference_paths, questioned_paths, model, device, calibration=None, batch_size=32):
    """Aggregate normalized embeddings into prototypes, then use the learned pair head."""
    def embed(paths):
        chunks=[]
        with torch.no_grad():
            for i in range(0,len(paths),batch_size):
                xs=torch.stack([preprocess_image(p) for p in paths[i:i+batch_size]]).to(device)
                chunks.append(model.encoder(xs))
        embs=torch.cat(chunks,dim=0)
        return torch.nn.functional.normalize(embs.mean(dim=0,keepdim=True),p=2,dim=1)
    model.eval(); er=embed(reference_paths); eq=embed(questioned_paths)
    with torch.no_grad(): logit=float(model.score_embeddings(er,eq).item())
    return {"raw_comparison_logit":logit,"same_writer_probability":calibrated_probability(logit,calibration),
            "reference_images":len(reference_paths),"questioned_images":len(questioned_paths),
            "probability_calibration":"Platt-calibrated" if calibration else "UNcalibrated sigmoid fallback; do not report as calibrated"}


def main():
    ap=argparse.ArgumentParser(description="Estimate whether reference and questioned handwriting were written by the same person.")
    ap.add_argument("--checkpoint",default="runs/handwriting/best.pt"); ap.add_argument("--calibration",default="runs/handwriting/calibration.json")
    ap.add_argument("--reference",nargs="+",required=True,help="PNG files and/or directories of reference word images")
    ap.add_argument("--questioned",nargs="+",required=True,help="PNG files and/or directories of questioned word images")
    args=ap.parse_args(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(args.checkpoint,map_location=device,weights_only=False); model=SiameseWriterModel(ckpt.get("embedding_dim",256)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    calibration=None
    if Path(args.calibration).exists(): calibration=json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    result=compare(image_paths(args.reference),image_paths(args.questioned),model,device,calibration)
    print(json.dumps(result,indent=2))

if __name__ == "__main__": main()
