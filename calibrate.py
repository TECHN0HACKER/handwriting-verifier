"""Fit Platt/logistic calibration on validation-pair scores only."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--validation-scores",default="val_scores.csv"); ap.add_argument("--output",default="runs/handwriting/calibration.json")
    ap.add_argument("--plot",default="runs/handwriting/validation_reliability.png"); args=ap.parse_args()
    with open(args.validation_scores,newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    scores=np.array([float(r["score"]) for r in rows]).reshape(-1,1); y=np.array([int(r["label"]) for r in rows])
    if len(set(y.tolist()))<2: raise ValueError("Calibration requires both positive and negative validation pairs")
    # Large C approximates unregularized 2-parameter Platt scaling while avoiding numerical blow-up.
    lr=LogisticRegression(C=1e6,solver="lbfgs",max_iter=2000); lr.fit(scores,y)
    probs=lr.predict_proba(scores)[:,1]
    params={"method":"Platt scaling / logistic regression","slope":float(lr.coef_[0,0]),"intercept":float(lr.intercept_[0]),
            "validation_pairs":int(len(y)),"validation_positive_rate":float(y.mean()),
            "prior_note":"Calibrated for the positive/negative pair prevalence represented in the validation score file; default evaluation files are approximately balanced.",
            "formula":"sigmoid(slope * model_logit + intercept)"}
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(params,indent=2),encoding="utf-8")
    print(f"Saved calibration to {out}; validation Brier={brier_score_loss(y,probs):.4f}; log-loss={log_loss(y,probs):.4f}")
    frac,mean=calibration_curve(y,probs,n_bins=10,strategy="uniform")
    plot=Path(args.plot); plot.parent.mkdir(parents=True,exist_ok=True)
    plt.figure(); plt.plot([0,1],[0,1],"--",label="ideal"); plt.plot(mean,frac,"o-",label="calibrated model")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed same-writer fraction"); plt.title("Validation reliability diagram"); plt.legend(); plt.tight_layout(); plt.savefig(plot,dpi=160); plt.close()
    print(f"Reliability diagram saved to {plot}")

if __name__ == "__main__": main()
