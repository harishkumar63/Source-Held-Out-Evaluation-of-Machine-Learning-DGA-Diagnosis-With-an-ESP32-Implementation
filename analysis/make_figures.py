"""make_figures.py - draw Figures 1-3 of the paper from the result files (plain matplotlib).

Usage:  python make_figures.py <out_dir>
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dga_core as C

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

def fig1(O):
    e9 = pd.read_csv(f"{O}/E9_protocol_effect_per_repeat.csv")
    protos = ["P1 random CV, all sources pooled", "P2 random CV, dev pool", "P3 grouped CV, dev pool",
              "P4 leave-one-source-out, dev pool", "P5 external IEC TC 10"]
    xl = ["Random CV\n(all sources)", "Random CV\n(development)", "Grouped CV\n(by transformer)", "Leave one\nsource out", "External test\n(IEC TC 10)"]
    series = [("RandomForest", "class", "Random forest, class-balanced", "#1f4e9c", "o"),
              ("RandomForest", "source", "Random forest, source-balanced", "#7f9fcf", "s"),
              ("Duval Triangle 1", "-", "Duval Triangle 1 (no training)", "#b35806", "D")]
    fig, ax = plt.subplots(figsize=(7.0, 2.9)); rng = np.random.default_rng(0); mean_cb = []
    for k, (m, w, lab, c, mk) in enumerate(series):
        for i, p in enumerate(protos):
            v = e9[(e9.protocol == p) & (e9.model == m) & (e9.weights == w)].accuracy.to_numpy() * 100
            x = i + (k - 1) * 0.2
            if len(v) > 1:
                ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=9, color=c, alpha=0.45, lw=0, zorder=2)
            ax.scatter([x], [v.mean()], s=34, marker=mk, color=c, zorder=3, label=lab if i == 0 else None, edgecolor="white", lw=0.5)
            if k == 0: mean_cb.append(v.mean())
    for i in [0, 3]:
        ax.annotate(f"{mean_cb[i]:.0f}%", (i - 0.2, mean_cb[i]), xytext=(-20, -3), textcoords="offset points",
                    fontsize=8, color="#1f4e9c", ha="right", va="center")
    ax.set_xticks(range(5)); ax.set_xticklabels(xl); ax.set_xlim(-0.75, 4.5)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(30, 92)
    ax.legend(loc="lower left")
    fig.savefig(f"{O}/figures/fig1_protocol_effect.png"); plt.close(fig)

def fig2(O):
    e8 = pd.read_csv(f"{O}/E8b_noise_TC10_per_draw.csv")
    s2 = [("Hybrid edge model (clean training)", "Hybrid edge model", "#1f4e9c"), ("EdgeRF alone (clean training)", "Edge forest alone", "#7f9fcf"),
          ("Duval Triangle 1", "Duval Triangle 1", "#b35806"), ("Duval Pentagon 1", "Duval Pentagon 1", "#e5a35a")]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for m, lab, c in s2:
        g = e8[e8.model == m].groupby("sigma").accuracy
        mu, sd = g.mean() * 100, g.std().fillna(0) * 100
        ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.13, lw=0)
        ax.plot(mu.index, mu.values, "-o", color=c, ms=3, lw=1.6 if lab.startswith("Hybrid") else 1.1, label=lab)
    ax.set_xlabel("Sensor error, σ of log-normal factor"); ax.set_ylabel("Accuracy on IEC TC 10 (%)")
    ax.set_ylim(32, 92); ax.set_xlim(-0.03, 1.03); ax.legend(loc="lower left")
    fig.savefig(f"{O}/figures/fig4_sensor_error.png"); plt.close(fig)

def fig3(O):
    pe = pd.read_csv(f"{O}/edge_model_TC10_predictions.csv"); p2 = pd.read_csv(f"{O}/E2_predictions_TC10.csv")
    labs = C.FAULTS + ["Other"]
    def cm(true, pred):
        pred = [p if p in C.FAULTS else "Other" for p in pred]
        M = pd.crosstab(pd.Categorical(true, C.FAULTS), pd.Categorical(pred, labs), dropna=False)
        return M.reindex(index=C.FAULTS, columns=labs, fill_value=0).to_numpy()
    mats = [("Duval Triangle 1", cm(p2["true"], p2["Duval Triangle 1"])),
            ("Hybrid edge model (ESP32 export)", cm(pe["true"], pe["device_output"]))]
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.0), constrained_layout=True)
    for ax, (name, M), L in zip(axs, mats, "ab"):
        R = M / M.sum(1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] > 0:
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8, color="white" if R[i, j] > 0.55 else "#222222")
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_yticks(range(6)); ax.set_yticklabels(C.FAULTS)
        ax.set_xlabel("Predicted"); acc = np.trace(M[:, :6]) / M.sum()
        ax.set_title(name)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
        ax.text(-0.12, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    axs[0].set_ylabel("Inspected fault")
    fig.savefig(f"{O}/figures/fig3_confusion_TC10.png"); plt.close(fig)

if __name__ == "__main__":
    O = sys.argv[1]; os.makedirs(f"{O}/figures", exist_ok=True)
    fig1(O); fig2(O); fig3(O)
