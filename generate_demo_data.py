"""Create a small deterministic data set solely for an end-to-end smoke run."""
import argparse
import pickle
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="Data/Bearing/load0.pkl")
parser.add_argument("--shift", type=float, default=0, help="frequency shift used to mimic a target machine")
parser.add_argument("--samples", type=int, default=8)
parser.add_argument("--length", type=int, default=512)
args = parser.parse_args()
rng = np.random.default_rng(0)
t = np.linspace(0, 1, args.length, endpoint=False)
data = {label: np.stack([np.sin(2 * np.pi * (freq + args.shift) * t) + .08 * rng.standard_normal(args.length) for _ in range(args.samples)]).astype("float32") for label, freq in enumerate((9, 27))}
path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
with path.open("wb") as f: pickle.dump(data, f)
print(f"wrote {path}: {len(data)} classes × {args.samples} signals × {args.length} points")
