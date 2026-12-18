"""make_revision_figures.py - Fig. 2: why accuracy falls on an unseen source (R2, R8, R1b)."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
R, O = sys.argv[1], sys.argv[2]
r2 = pd.read_csv(f"{R}/R2_size_matched.csv"); lb = pd.read_csv(f"{R}/R1b_loso_per_source.csv")
order = ["NCEPR", "IEEE DataPort", "NE Grid + Fujian", "Published cases"]
xl = ["NCEPR\n351", "IEEE\nDataPort\n80", "NE Grid +\nFujian\n51", "Published\ncases\n31"]
r2 = r2.set_index("source").loc[order]
duv = lb[lb.model == "Duval Triangle 1"].set_index("held_out").loc[order].accuracy
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1]), constrained_layout=True)
ser = [("Grouped CV, full training set", r2.grouped_full, "#1f4e9c"),
       ("Grouped CV, training cut to LOSO size", r2.grouped_size_matched, "#7f9fcf"),
       ("Source held out (LOSO)", r2.loso, "#c0392b")]
x = np.arange(4); w = 0.24
for k, (lab, v, c) in enumerate(ser):
    a.bar(x + (k - 1) * w, v.values * 100, w, color=c, label=lab)
a.scatter(x + 1.5 * w + 0.02, duv.values * 100, marker="D", s=18, color="#b35806", zorder=3, label="Duval Triangle 1")
a.set_xticks(x); a.set_xticklabels(xl); a.set_xlabel("Held-out source (records)"); a.set_ylabel("Accuracy (%)"); a.set_ylim(0, 100)
a.text(-0.02, 1.06, "a", transform=a.transAxes, fontweight="bold", fontsize=10)
lc = pd.read_csv(f"{R}/R8_learning_curve.csv", header=[0, 1], index_col=0)
n = lc.index.astype(int); mu = lc[("accuracy", "mean")] * 100; sd = lc[("accuracy", "std")] * 100
b.fill_between(n, mu - sd, mu + sd, color="#1f4e9c", alpha=0.15, lw=0)
b.plot(n, mu, "-o", color="#1f4e9c", ms=3, label="Grouped CV, all dev. sources (b)")
b.scatter([162], [r2.loc["NCEPR", "loso"] * 100], color="#c0392b", s=22, zorder=3, label="NCEPR held out (b; 162 training records)")
b.set_xlabel("Training records"); b.set_ylabel("Accuracy (%)"); b.set_ylim(0, 100); b.set_xlim(40, 430)
b.text(-0.04, 1.06, "b", transform=b.transAxes, fontweight="bold", fontsize=10)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="outside upper center", ncol=3)
fig.savefig(f"{O}/fig2_shift_vs_size.png"); plt.close(fig)
