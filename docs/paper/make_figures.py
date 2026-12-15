"""Figures for the technical report, drawn only from the committed files in results/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("results")
OUT = Path("docs/paper/figures")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"static": "#6b7280", "drift_only": "#d97706", "shiftguard": "#2563eb"}
NAME = {"static": "Static", "drift_only": "Drift-only", "shiftguard": "ShiftGuard"}

# 1. per-seed suite totals (v1, from the archive)
runs = pd.read_csv(R / "v1" / "stream" / "stream_runs.csv")
suite = json.loads((R / "v1" / "confirmatory.json").read_text())["suite"]
runs = runs[runs.scenario.isin(suite) & runs.policy.isin(COL)]
tot = runs.groupby(["seed", "policy"])[["decision_errors", "harmful_updates", "verified_labels"]].sum().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
for ax, (m, lab) in zip(axes, [("decision_errors", "Decision errors"), ("harmful_updates", "Harmful updates"), ("verified_labels", "Verified labels")]):
    for i, pol in enumerate(COL):
        v = tot[tot.policy == pol][m]
        ax.bar(i, v.mean(), color=COL[pol], width=0.65)
        ax.scatter([i] * len(v), v, s=6, color="black", alpha=0.5, zorder=3)
    ax.set_xticks(range(3), [NAME[p] for p in COL])
    ax.set_title(lab)
fig.tight_layout()
fig.savefig(OUT / "suite_totals.pdf")

# 2. confirmatory paired differences (v1)
c = json.loads((R / "v1" / "confirmatory.json").read_text())
rows = [c["primary"]] + c["secondary"]
lab = {"harmful_updates": "Harmful updates", "decision_errors": "Decision errors", "unnecessary_retrains": "Unneeded retrains", "cost": "Total cost"}
fig, axes = plt.subplots(1, len(rows), figsize=(7.0, 1.7))
for ax, r in zip(axes, rows):
    ok = r.get("verdict", "ShiftGuard better") == "ShiftGuard better"
    ax.errorbar([0], [r["mean_diff"]], yerr=[[r["mean_diff"] - r["ci95_low"]], [r["ci95_high"] - r["mean_diff"]]], fmt="o", color="#2563eb" if ok else "#6b7280", capsize=3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks([])
    ax.set_title(f"{lab[r['metric']]}\nvs {NAME[r['b']].lower()}", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "confirmatory.pdf")

# 3. offline balanced accuracy
off = pd.read_csv(R / "offline_summary.csv")
off = off[off.experiment.isin(["E1", "E2", "E3"])]
order = ["clean", "lighting", "blur", "noise", "heavy_blur", "camera_shift", "jpeg", "lens_dirt"]
bb = {"handcrafted": ("Handcrafted", "#9ca3af"), "resnet18": ("ResNet18", "#d97706"), "dinov2_vits14": ("DINOv2-S/14", "#2563eb")}
fig, ax = plt.subplots(figsize=(3.4, 2.0))
for k, (n, col) in bb.items():
    s = off[off.backbone == k].set_index("variant").loc[order]
    ax.errorbar(range(len(order)), s.balanced_acc, yerr=s.balanced_acc_ci95, label=n, color=col, marker="o", ms=3, capsize=2)
ax.set_xticks(range(len(order)), [o.replace("_", " ") for o in order], rotation=35, ha="right")
ax.set_ylabel("Balanced accuracy")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(OUT / "offline.pdf")

# 4. Amendment 1: trade-off view and per-seed operational cost
an_path = R / "amendment1" / "analysis.json"
if an_path.exists():
    an = json.loads(an_path.read_text())
    if "pareto" in an:
        pts = pd.DataFrame(an["pareto"])
        main = {"static", "drift_only", "drift_gate_m", "periodic_m", "shadow_m", "unc_review", "shiftguard", "sg_budget"}
        pts = pts[pts.policy.isin(main)]
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
        for ax, y, ylab in ((axes[0], "decision_errors", "Decision errors"), (axes[1], "harmful_updates", "Harmful updates")):
            for _, r in pts.iterrows():
                front = not r.dominated_by
                col = "#2563eb" if r.policy.startswith(("shiftguard", "sg_")) else "#6b7280"
                ax.scatter(r.verified_labels, r[y], s=22 if front else 12, color=col, marker="o" if front else "x")
                ax.annotate(r.policy.replace("_", " "), (r.verified_labels, r[y]), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
            ax.set_xlabel("Verified labels (per seed, suite)")
            ax.set_ylabel(ylab)
        fig.tight_layout()
        fig.savefig(OUT / "pareto.pdf")
    stream = R / "stream" / "stream_runs.csv"
    if stream.exists() and "confirmatory" in an:
        r = pd.read_csv(stream)
        r = r[r.seed.isin(an["confirmatory"]["seeds"]) & r.scenario.isin(an["confirmatory"]["suite"])]
        pols = ["static", "drift_only", "drift_gate_m", "periodic_m", "shadow_m", "unc_review", "shiftguard", "sg_budget"]
        t = r[r.policy.isin(pols)].groupby(["seed", "policy"]).operational_cost.sum().reset_index()
        fig, ax = plt.subplots(figsize=(7.0, 2.0))
        for i, pol in enumerate(pols):
            v = t[t.policy == pol].operational_cost
            ax.bar(i, v.mean(), color="#2563eb" if pol in ("shiftguard", "sg_budget") else "#9ca3af", width=0.65)
            ax.scatter([i] * len(v), v, s=5, color="black", alpha=0.5, zorder=3)
        ax.set_xticks(range(len(pols)), [q.replace("_", " ") for q in pols], fontsize=7)
        ax.set_ylabel("Operational cost per seed")
        fig.tight_layout()
        fig.savefig(OUT / "am_cost.pdf")
print("ok")
