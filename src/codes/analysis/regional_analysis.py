"""Recompute 100K paired estimates from the archived experiment CSVs."""

from pathlib import Path
import argparse

src = Path(__file__).resolve().parents[2]
experiment = src / "experiment_2_regional"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=src / "codes/reports/regional")
parser.add_argument(
    "--scores", type=Path, default=experiment / "results/region_scores.csv"
)
args = parser.parse_args()
outdir = args.out
outdir.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

rng = np.random.default_rng(42)
glob = "psnr ssim lpips dists topiq_fr dsl_fiqa".split()
loc = glob[:4]


def get(path, keys, metrics):
    d = pd.read_csv(path, float_precision="round_trip")
    if "run" in d:
        d[["scale", "model"]] = d.run.str.split("_100k_", expand=True)
        d["model"] = d.model.replace({"PA-SFIR": "Ours"})
    d = d.set_index(keys + ["model"]).sort_index()
    assert d.index.is_unique
    a, b = (d.xs(k, level="model") for k in ["Ours", "SwinIR-S"])
    assert a.index.equals(b.index) and (a.isna() == b.isna()).all().all()
    out = a[metrics] - b[metrics]
    out[["lpips", "dists"]] *= -1
    return a, b, out


A, B, G = get(
    src / "experiment_1_global/results/per_image.csv", ["scale", "image"], glob
)
a, b, L = get(args.scores, ["scale", "image", "region"], loc)
assert len(G) == 250 and len(L) == 1934
for k in ["area", "purity"]:
    assert (a[k] == b[k]).all()
d = L.join(G.add_prefix("g_")).join(a[["area", "purity"]])
d["weighted_error_change"] = d.area * (a.mse - b.mse)
d["total_error_change"] = a.global_mse - b.global_mse
assert d.g_psnr.notna().all()
d.to_csv(outdir / "paired.csv")


def interval(t):
    x = np.array(t)
    return list(np.quantile(rng.choice(x, (10000, len(x))).mean(1), [0.025, 0.975]))


def rho(x, y):
    return spearmanr(x, y).statistic


def rho_ci(x, y):
    ix = rng.integers(len(x), size=(2000, len(x)))
    u, v = [rankdata(np.array(z)[ix], axis=1) - (len(x) + 1) / 2 for z in (x, y)]
    return list(
        np.quantile(
            (u * v).sum(1) / np.sqrt((u**2).sum(1) * (v**2).sum(1)), [0.025, 0.975]
        )
    )


def save(rows, cols, name):
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(outdir / (name + ".csv"), index=False)
    return df


s = []
c = []
area = []
cross = []
for (scale, r), t in d.groupby(level=["scale", "region"]):
    t = t.droplevel(["scale", "region"])
    for k in loc:
        f = t.dropna(subset=[k])
        v = f[k]
        s.append(
            [
                scale,
                r,
                k,
                len(v),
                a.loc[(scale, slice(None), r), k].mean(),
                b.loc[(scale, slice(None), r), k].mean(),
                v.mean(),
                *interval(v),
                (v > 0).sum(),
                (v == 0).sum(),
            ]
        )
        area.append(
            [
                scale,
                r,
                k,
                len(v),
                f.area.median(),
                f.purity.median(),
                rho(f.area, v),
                *rho_ci(f.area, v),
            ]
        )
        for g in glob:
            x = f["g_" + g]
            win = x > 0
            rev = win & (v < 0)
            c.append(
                [
                    scale,
                    r,
                    g,
                    k,
                    len(v),
                    win.sum(),
                    rev.sum(),
                    rev.sum() / win.sum(),
                    rho(x, v),
                    *rho_ci(x, v),
                ]
            )
for r, t in d.groupby(level="region"):
    for g in ["psnr", "topiq_fr", "dsl_fiqa"]:
        for k in loc:
            p = (
                t.dropna(subset=[k])
                .reset_index()
                .pivot(index="image", columns="scale", values=["g_" + g, k])
                .dropna()
            )
            w = p["g_" + g] > 0
            rev = (p[k] < 0) & w
            idx = rng.integers(len(w), size=(10000, len(w)))
            z = rev.to_numpy()[idx].sum(1) / w.to_numpy()[idx].sum(1)
            rate = rev.sum() / w.sum()
            cross.append(
                [
                    r,
                    g,
                    k,
                    len(p),
                    rate.x8 - rate.x4,
                    *np.quantile(z[:, 1] - z[:, 0], [0.025, 0.975]),
                ]
            )
S = save(s, "scale region metric n ours baseline benefit lo hi wins ties", "regional")
C = save(
    c,
    "scale region global_metric local_metric n global_wins reversals rate rho rho_lo rho_hi",
    "association",
)
T = save(cross, "region global_metric local_metric n rate_change lo hi", "scale_change")
H = save(
    area, "scale region metric n median_fraction median_purity area_rho lo hi", "area"
)
R = []
for scale, f in d.reset_index().groupby("scale"):
    for k in loc:
        for drop in [False, True]:
            h = f.dropna(subset=[k])
            h = h[h.region != "face"] if drop else h
            v = [rho(u.area, u[k]) for _, u in h.groupby("image")]
            R.append([scale, k, drop, len(v), np.mean(v), *interval(v)])
W = save(R, "scale metric exclude_composite n mean_rho lo hi", "within_portrait")
for sc in ["x4", "x8"]:
    print(sc)
    q = S[S.scale == sc].pivot(index="region", columns="metric", values="benefit")
    for m in ["psnr", "topiq_fr", "dsl_fiqa"]:
        j = C[
            (C.scale == sc) & (C.global_metric == m) & (C.local_metric == "psnr")
        ].set_index("region")
        q[m + " rev"] = j.reversals.astype(str) + "/" + j.global_wins.astype(str)
        q[m + " rho"] = j.rho
    print(q.round(5).to_string())
print(H.query("scale=='x8' and metric=='psnr'").round(4).to_string(index=False))
print(W.round(4).to_string(index=False))
print(T.query("region=='eyes'").round(4).to_string(index=False))

f = d.reset_index()
rows = []
rng = np.random.default_rng(42)
for r, g in f.groupby("region"):
    for k in ["g_psnr", "g_topiq_fr", "g_dsl_fiqa"]:
        h = g.pivot(index="image", columns="scale", values=["psnr", k]).dropna()
        h = h[(h[k] > 0).all(axis=1)]
        x = h.psnr.x4 < 0
        y = h.psnr.x8 < 0
        diff = y.astype(float) - x.astype(float)
        lo, hi = np.quantile(
            rng.choice(diff.to_numpy(), (10000, len(h))).mean(1), [0.025, 0.975]
        )
        rows.append(
            [
                r,
                k,
                len(h),
                x.sum(),
                y.sum(),
                (x & ~y).sum(),
                (~x & y).sum(),
                diff.mean(),
                lo,
                hi,
            ]
        )
same = pd.DataFrame(
    rows, columns="region metric n losses4 losses8 only4 only8 change lo hi".split()
)
same.to_csv(outdir / "common_winners.csv", index=False)
print(same[same.region.isin(["eyes", "lips"])].round(4).to_string(index=False))
