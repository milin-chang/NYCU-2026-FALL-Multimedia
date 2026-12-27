"""Compute full-reference TOPIQ on aligned 100K RGB images."""

import argparse, csv
from pathlib import Path
from regional_io import HR, OUTPUT, cases, rgb

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sr", type=Path, required=True)
parser.add_argument("--hr", type=Path, default=HR)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
import torch, pyiqa

metric = pyiqa.create_metric("topiq_fr", device=args.device).eval()


def tensor(path):
    return (
        torch.from_numpy(rgb(path).copy())
        .permute(2, 0, 1)[None]
        .to(args.device, dtype=torch.float32)
        / 255
    )


OUTPUT.mkdir(exist_ok=True, parents=True)
with torch.inference_mode(), (OUTPUT / "topiq_fr.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["scale", "model", "image", "topiq_fr"])
    for scale, model, p, h in cases(args.sr, args.hr):
        torch.manual_seed(42)
        score = metric(tensor(p), tensor(h))
        if not torch.isfinite(score).all():
            raise ValueError(p)
        writer.writerow([scale, model, p.name, score.item()])
