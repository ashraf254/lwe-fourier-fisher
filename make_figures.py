import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from theory import moments

C = {"LIN": "#257de0", "SCORE": "#f47230", "PEEL": "#00b894", "CIRC": "#f2a600", "MLP": "#ee7fac", "TRF": "#6a4ce2"}
MK = {"LIN": "o", "SCORE": "s", "PEEL": "^", "CIRC": "D", "MLP": "v", "TRF": "P"}
LBL = {"LIN": "LIN (least squares)", "SCORE": "SCORE (one-step, Fisher-optimal)", "PEEL": "PEEL (score peeling)",
       "CIRC": "CIRC (circular regression)", "MLP": "MLP + distinguisher", "TRF": "Transformer + distinguisher"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300})
ph = json.load(open("res_phase.json")); sc = json.load(open("res_scaling.json"))
ph2 = json.load(open("res_phase2.json"))  # 100-trial grid for calibration
bk = json.load(open("res_bkz.json")); nn = json.load(open("res_nn.json"))

# ---------------- Fig 1: calibration
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for meth, key, pk in [("LIN", "LIN1", "pred_LIN"), ("SCORE", "SCORE", "pred_SCORE"), ("PEEL", "PEEL", "pred_PEEL")]:
    x = np.array([r[pk] for r in ph2]); y = np.array([r[key] for r in ph2])
    lo = np.array([r[key + "_lo"] for r in ph2]); hi = np.array([r[key + "_hi"] for r in ph2])
    ax[0].errorbar(x, y, yerr=[y - lo, hi - y], fmt=MK[meth], ms=5, color=C[meth], ecolor=C[meth],
                   elinewidth=0.5, capsize=0, mec="white", mew=0.5, alpha=0.9, label=LBL[meth].split(" (")[0], zorder=3)
ax[0].set_title("(a) Synthetic reduced LWE (n=64, 100 trials)", loc="left")
for lab, kx, ky, meth in [("one-step, Gaussian model", "pred_SCORE_hom", "SCORE", "LIN"),
                          ("one-step, Fourier model", "pred_SIN_fourier", "SIN", "SCORE"),
                          ("PEEL, Fourier model", "pred_PEEL_fourier", "PEEL", "PEEL")]:
    ax[1].scatter([r[kx] for r in bk], [r[ky] for r in bk], s=22, marker=MK[meth], color=C[meth],
                  edgecolor="white", linewidth=0.6, label=lab, zorder=3)
ax[1].set_title("(b) Real BKZ-reduced LWE (n=80, q=3329)", loc="left")
for a in ax:
    a.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", zorder=1)
    a.set_xlabel("Predicted success probability"); a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03); a.legend(loc="upper left", fontsize=8)
ax[0].set_ylabel("Observed exact-recovery rate")
fig.tight_layout(); fig.savefig("fig1_calibration.png"); plt.close(fig)

# ---------------- Fig 2: success vs m at four rho levels
fig, axs = plt.subplots(1, 4, figsize=(7.4, 3.0), sharey=True)
for a, sa in zip(axs, [500, 600, 650, 700]):
    rows = sorted([r for r in ph if r["sa"] == sa], key=lambda r: r["m"]); ms = [r["m"] for r in rows]
    for meth in ["LIN", "SCORE", "PEEL", "CIRC"]:
        a.plot(ms, [r["SCORE+CIRC" if meth == "CIRC" else meth] for r in rows], marker=MK[meth], ms=5, color=C[meth], label=LBL[meth])
    for meth in ["SCORE", "PEEL"]:
        a.plot(ms, [r["pred_" + meth] for r in rows], color=C[meth], lw=1.2, ls=":")
    mr = sorted([r for r in nn if r["method"] == "MLP" and r["sa"] == sa], key=lambda r: r["m"])
    a.plot([r["m"] for r in mr], [r["success"] for r in mr], marker=MK["MLP"], ms=6, ls="none", color=C["MLP"], label=LBL["MLP"])
    a.set_xscale("log"); a.set_title(f"ρ = {rows[0]['rho']:.2f}", loc="left"); a.set_xlabel("samples m")
axs[0].set_ylabel("Exact-recovery rate")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig("fig2_success_vs_m.png"); plt.close(fig)

# ---------------- Fig 3: sample complexity
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for n, ls in zip([64, 128, 256], ["-", "--", ":"]):
    rows = sorted([r for r in sc if r["n"] == n], key=lambda r: r["h"]); hs = [r["h"] for r in rows]
    ax[0].plot(hs, [r["pred_m_SCORE"] for r in rows], color="#999999", ls=ls, lw=1.2)
    ax[0].plot(hs, [r["m_SCORE"] for r in rows], color=C["SCORE"], ls="none", marker=MK["SCORE"], ms=5)
    for meth in ["PEEL", "CIRC"]:
        ax[0].plot(hs, [r["m_" + meth] for r in rows], color=C[meth], ls="none", marker=MK[meth], ms=5)
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xticks([4, 8, 16]); ax[0].set_xticklabels(["4", "8", "16"])
ax[0].set_xlabel("Hamming weight h"); ax[0].set_ylabel("m* (50% exact recovery)")
ax[0].set_title("(a) ρ = 0.40, n ∈ {64,128,256}", loc="left")
from matplotlib.lines import Line2D
ax[0].legend([Line2D([], [], color="#999999", lw=1.2), Line2D([], [], color=C["SCORE"], marker="s", ls="none"),
              Line2D([], [], color=C["PEEL"], marker="^", ls="none"), Line2D([], [], color=C["CIRC"], marker="D", ls="none")],
             ["SCORE theory", "SCORE observed", "PEEL observed", "CIRC observed"], fontsize=7.5, loc="center right")
# (b) closed-form growth of m* with rho
rhos = np.linspace(0.15, 0.7, 60); q = 3329; n, h = 64, 6
cn = (np.sqrt(2 * np.log(n - h)) + np.sqrt(2 * np.log(h))) ** 2
exact = [cn / ((r * q) ** 2 / h * moments(q, r * q)["SCORE"][0]) for r in rhos]
asym = [cn * h * np.exp(4 * np.pi ** 2 * r ** 2) / (8 * np.pi ** 2 * r ** 2) for r in rhos]
ax[1].plot(rhos, exact, color=C["SCORE"], label="Fisher-information m*")
ax[1].plot(rhos, asym, color="#999999", ls="--", lw=1.2, label=r"$c_n h\,e^{4\pi^2\rho^2}/(8\pi^2\rho^2)$")
ax[1].axvline(0.5, color="#666666", lw=1, ls=":"); ax[1].text(0.505, 2e2, "VERDE\nthreshold", fontsize=7.5, color="#666666")
ax[1].set_yscale("log"); ax[1].set_xlabel("ρ"); ax[1].set_ylabel("predicted m* (n=64, h=6)")
ax[1].set_title("(b) Exponential sample wall", loc="left"); ax[1].legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("fig3_sample_complexity.png"); plt.close(fig)

# ---------------- Fig 4: BKZ Fourier profile
pr = json.load(open("bkz_profile_w25.json")); idx = np.arange(len(pr["sig"]))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].plot(idx, pr["sig"], color=C["LIN"]); ax[0].axhline(q / np.sqrt(12), color="#999999", ls="--", lw=1)
ax[0].text(45, q / np.sqrt(12) + 25, "uniform: q/√12", fontsize=7.5, color="#666666")
ax[0].set_xlabel("column index i"); ax[0].set_ylabel("std of reduced column"); ax[0].set_title("(a) Column spread (w=25)", loc="left")
ax[1].plot(idx, pr["phi"], color=C["PEEL"], label="φᵢ = E cos(θaᵢ)  (masking factor)")
ax[1].plot(idx, np.array(pr["psi"]) / (q / (2 * np.pi)), color=C["SCORE"], label="ψᵢ/(q/2π)  (self signal)")
ax[1].axvspan(-0.5, 8.5, color="#f2f2f2", zorder=0); ax[1].text(10, 0.12, "← cruel columns", fontsize=7.5, color="#666666")
ax[1].set_xlabel("column index i"); ax[1].set_title("(b) Fourier profile", loc="left"); ax[1].legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig("fig4_bkz_profile.png"); plt.close(fig)
print("figures written")
