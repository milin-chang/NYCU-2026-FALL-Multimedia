"""Recompute masked PSNR from PNGs and optionally score rectangular crops."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from regional_io import HR, MASKS, OUTPUT, EXP, cases, rgb


def crop_scorer(device):
    import torch, lpips, piq, DISTS_pytorch

    lp = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    di = DISTS_pytorch.DISTS(load_weights=True).eval().to(device)

    @torch.inference_mode()
    def score(sr, hr, box):
        l, t, r, b = box
        x, y = [
            torch.from_numpy(a[t:b, l:r].copy())
            .permute(2, 0, 1)[None]
            .to(device, dtype=torch.float32)
            / 255
            for a in (sr, hr)
        ]
        return piq.ssim(x, y).item(), lp(2 * x - 1, 2 * y - 1).item(), di(x, y).item()

    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sr", type=Path, required=True)
    p.add_argument("--hr", type=Path, default=HR)
    p.add_argument("--masks", type=Path, default=MASKS)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument(
        "--crops", choices=["cpu", "cuda"], help="Also compute SSIM, LPIPS and DISTS"
    )
    args = p.parse_args()
    score = crop_scorer(args.crops) if args.crops else None
    with (EXP / "results/region_scores.csv").open() as f:
        archived = {
            (r["scale"], r["model"], r["image"], r["region"]): float(r["psnr"])
            for r in csv.DictReader(f)
        }
    rows = []
    errors = []
    for scale, model, path, target in cases(args.sr, args.hr):
        fn = path.name
        model = "Ours" if model == "PA-SFIR" else model
        sr, hr = rgb(path), rgb(target)
        with Image.open(args.masks / fn) as im:
            mask = np.asarray(im)
        info = json.loads((args.masks / (fn + ".json")).read_text())
        counts = np.bincount(mask.ravel(), minlength=19)
        mse = np.square(sr.astype(float) - hr).mean(2)
        sums = np.bincount(mask.ravel(), weights=mse.ravel(), minlength=19)
        total = mse.mean()
        for region, v in info.items():
            n = v["count"]
            if counts[v["classes"]].sum() != n:
                raise ValueError((fn, region, "mask count"))
            if not v["box"]:
                continue
            l, t, r, b = v["box"]
            val = sums[v["classes"]].sum() / n
            psnr = 10 * np.log10(255**2 / val)
            key = (scale, model, fn, region)
            errors.append(abs(psnr - archived.pop(key)))
            roi = (
                score(sr, hr, v["box"])
                if score and min(r - l, b - t) >= 64
                else ("", "", "")
            )
            rows.append(
                [*key, n / mask.size, n / ((r - l) * (b - t)), psnr, *roi, val, total]
            )
    if archived:
        raise ValueError("Missing region entries")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / ("region_scores.csv" if score else "masked_psnr.csv")
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "scale model image region area purity psnr ssim lpips dists mse global_mse".split()
        )
        w.writerows(rows)
    print(dest, len(rows), "max absolute PSNR difference (dB)", max(errors))


if __name__ == "__main__":
    main()
