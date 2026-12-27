"""Plot reversal rates and mouth PSNR from paired regional scores."""

from pathlib import Path
import argparse

src = Path(__file__).resolve().parents[2]
experiment = src / "experiment_2_regional"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=src / "codes/reports/regional")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

parser.add_argument("--results", type=Path, default=experiment / "results")
args = parser.parse_args()
results = args.results
outdir = args.out
outdir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
d = pd.read_csv(results / "paired.csv")
R = ["face", "skin", "hair", "background", "eyebrows", "eyes", "nose", "lips"]
names = ["Face", "Skin", "Hair", "Background", "Brows", "Eyes", "Nose", "Mouth"]
c = pd.read_csv(results / "association.csv")
f, axs = plt.subplots(
    1, 3, figsize=(7, 2.62), gridspec_kw={"width_ratios": [1.18, 1, 1]}
)
for i, (ax, k, title) in enumerate(
    zip(axs, ["psnr", "topiq_fr", "dsl_fiqa"], ["PSNR", "TOPIQ-FR", "DSL-FIQA"])
):
    for s, color, dy in [("x4", "#116584", -0.155), ("x8", "#c54d17", 0.155)]:
        z = (
            c.query('global_metric==@k and local_metric=="psnr" and scale==@s')
            .set_index("region")
            .loc[R]
        )
        y = np.arange(8) + dy
        ax.barh(y, z.rate * 100, height=0.28, color=color, label=s[1] + "×")
        for j, (_, row) in enumerate(z.iterrows()):
            ax.text(
                row.rate * 100 + 1.4,
                y[j],
                f"{row.rate:.0%}",
                va="center",
                fontsize=6.7,
                color=color,
            )
    ax.set_xlim(0, 81)
    ax.set_ylim(7.6, -0.6)
    ax.set_yticks(range(8), names if i == 0 else [])
    ax.set_xticks([0, 20, 40, 60], ["0", "20", "40", "60%"])
    ax.xaxis.grid(True, color="#ededed", lw=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)
    ax.set_title(title, fontsize=9.5, weight="bold")
axs[0].legend(frameon=False, loc="upper right", borderaxespad=0, fontsize=8)
f.tight_layout(pad=0.4)
f.savefig(outdir / "rates.png", dpi=300)
f, axs = plt.subplots(1, 2, figsize=(3.4, 1.94), sharey=True)
for ax, k, name in zip(axs, ["g_topiq_fr", "g_dsl_fiqa"], ["TOPIQ-FR", "DSL-FIQA"]):
    t = d.query("region=='lips' and scale=='x8'")
    ax.axhline(0, color="#71828f", lw=0.6)
    ax.axvline(0, color="#71828f", lw=0.6)
    rev = (t[k] > 0) & (t.psnr < 0)
    ax.scatter(
        t[k], t.psnr, s=6, c=np.where(rev, "#c54d17", "#116584"), alpha=0.78, lw=0
    )
    ax.set_xlabel("Δ" + name, labelpad=2)
    ax.tick_params(labelsize=6.8, pad=1)
    ax.set_title(f"ρ = {t[k].corr(t.psnr, method='spearman'):.3f}", fontsize=8)
    ax.locator_params(axis="x", nbins=3)
axs[0].set_ylabel("Mouth ΔPSNR (dB)", fontsize=8)
f.tight_layout(pad=0.3)
f.savefig(outdir / "scatter.png", dpi=300)
