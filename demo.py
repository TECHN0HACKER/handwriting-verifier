"""Quick end-to-end smoke demo: synthetic tensor shapes, or compare real image paths."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from model import SiameseWriterModel, smoke_test
from predict import compare, image_paths


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",default=None); ap.add_argument("--calibration",default=None)
    ap.add_argument("--reference",nargs="*",default=[]); ap.add_argument("--questioned",nargs="*",default=[]); args=ap.parse_args()
    if not args.checkpoint:
        smoke_test("cuda" if torch.cuda.is_available() else "cpu")
        print("Synthetic model test passed. For real inference, supply --checkpoint, --reference and --questioned.")
        return
    if not args.reference or not args.questioned: ap.error("With --checkpoint, also provide --reference and --questioned")
    import json as json_module
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(args.checkpoint,map_location=device,weights_only=False); model=SiameseWriterModel(ckpt.get("embedding_dim",256)).to(device)
    model.load_state_dict(ckpt["model_state_dict"]); calibration=None
    if args.calibration and Path(args.calibration).exists(): calibration=json_module.loads(Path(args.calibration).read_text(encoding="utf-8"))
    print(json.dumps(compare(image_paths(args.reference),image_paths(args.questioned),model,device,calibration),indent=2))

if __name__ == "__main__": main()
