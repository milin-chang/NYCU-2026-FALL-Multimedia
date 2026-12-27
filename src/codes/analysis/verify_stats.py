from pathlib import Path
import numpy as np
import pandas as pd

variants = ["full", "no_gain", "no_wavelet", "patch64"]
rep = Path(__file__).resolve().parents[2] / "experiment_ablation/results/diagnostics"
from scipy.stats import wilcoxon, rankdata

regions = "face eyes eyebrows nose lips skin hair background".split()
metrics = "psnr mae gradient lap_mae ssim lpips dists fsim".split()
families = {
    "global": "psnr ssim lpips dists ms_ssim fsim vifp uqi",
    "frequency": "LL LH HL HH hf_rmse energy_gap gradient fft_high",
    "face": "detected independent_cos independent_deg fixed_cos fixed_deg landmark_valid nme ifqa dsl_fiqa",
    "mask": " ".join(r + "_" + m for r in regions for m in metrics[:4]),
    "crop": " ".join(r + "_" + m for r in regions for m in metrics[4:]),
}


def sign(m):
    return (
        1
        if m.split("_")[-1]
        in "psnr ssim fsim vifp uqi detected cos valid ifqa fiqa".split()
        else -1
    )


def compute(d):

    summary = []
    pairs = []
    for family, names in families.items():
        for m in names.split():
            if m not in d:
                continue
            a = (
                d.pivot(index="image", columns="variant", values=m)
                .reindex(columns=variants)
                .dropna()
            )
            n = len(a)
            if not n:
                continue
            for v in variants:
                x = a[v]
                summary.append([family, m, v, n, x.mean(), x.std(), x.median()])
            idx = np.random.default_rng(42).integers(n, size=(10000, n))
            for v in variants[1:]:
                x = sign(m) * (a.full - a[v]).values
                lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
                p = wilcoxon(x, method="approx").pvalue if x.any() else 1
                pairs.append(
                    [
                        family,
                        m,
                        v,
                        n,
                        x.mean(),
                        np.median(x),
                        np.sign(x) @ rankdata(abs(x))
                        if not (x == 0).any()
                        else np.sign(x[x != 0]) @ rankdata(abs(x[x != 0])),
                        lo,
                        hi,
                        (x > 0).sum(),
                        (x == 0).sum(),
                        (x < 0).sum(),
                        p,
                    ]
                )
    s = pd.DataFrame(summary, columns="family metric variant n mean std median".split())
    b = pd.DataFrame(
        pairs,
        columns="family metric vs n gain median_diff rank_balance low high W T L p".split(),
    )
    for _, g in b.groupby("family"):
        p = g.p.sort_values()
        b.loc[p.index, "holm"] = np.minimum(
            1, np.maximum.accumulate(p.values * np.arange(len(p), 0, -1))
        )

    return s, b


if __name__ == "__main__":
    data = pd.read_csv(rep / "per_image.csv")
    assert len(data) == 500 and data.image.nunique() == 125
    summary, paired = compute(data)
    for name, result in [("summary", summary), ("paired", paired)]:
        saved = pd.read_csv(rep / (name + ".csv"))
        pd.testing.assert_frame_equal(
            result, saved, check_dtype=False, rtol=1e-8, atol=1e-10
        )
        print(name, len(result), "rows verified")
