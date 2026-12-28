"""Amendment 16 (docs/AMENDMENT_16.md): how should the model adapt once a shift is confirmed?

ShiftGuard adapts by refitting a small head on FROZEN foundation-model features. This experiment
compares that choice with the alternatives a foundation-model course expects, on the same data,
the same labelled budget and the same CPU runner, and reports compute and inference cost:

  static     frozen DINOv2-S/14 features, head fitted on clean training images only (no adaptation)
  refit      frozen features, head refitted on clean training images + N labelled shifted images
             (what ShiftGuard does after a confirmed change)
  lora       DINOv2-S/14 with rank-8 LoRA on every attention qkv projection + linear head, trained
             on the same images (parameter-efficient adaptation)
  full       every DINOv2-S/14 weight + linear head trained on the same images (full fine-tuning)
  zeroshot   CLIP ViT-B/16 with text prompts, no training and no labels (prompting)

Hyperparameters are standard defaults, fixed in params.yaml (amendment16) and NOT tuned.

  python -m shiftguard.adaptation run --seed 1900 --shift heavy_blur   # one job (CI)
  python -m shiftguard.adaptation                                      # analyse the merged jobs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_params, path
from .stats import holm

METHODS = ("static", "refit", "lora", "full", "zeroshot")
PRETTY_CAT = {
    "candle": "candle",
    "capsules": "capsules",
    "cashew": "cashew",
    "chewinggum": "chewing gum",
    "fryum": "fryum",
    "pcb1": "printed circuit board",
}
NORMAL = ["a photo of a flawless {}", "a photo of a perfect {}", "a photo of an intact {}"]
ANOMALOUS = ["a photo of a damaged {}", "a photo of a {} with a defect", "a photo of a broken {}"]


# ---------------------------------------------------------------- data


def split_column(seed: int) -> np.ndarray:
    proc = path(load_params()["data"]["processed_dir"], "x").parent
    for f in ["splits.csv"] + sorted(p.name for p in proc.glob("splits_amendment*.csv")):
        s = pd.read_csv(proc / f)
        if f"seed_{seed}" in s:
            return s[f"seed_{seed}"].to_numpy()
    raise KeyError(f"no split for seed {seed}")


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def adaptation_set(y: np.ndarray, pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n labelled images from the stream pool, stratified by label (same draw for every method)."""
    rng = np.random.default_rng([1616, seed])
    pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
    k = max(1, round(n * len(pos) / len(pool)))
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, n - k, replace=False)]))


# ---------------------------------------------------------------- torch models


def _tensor(torch, imgs: np.ndarray, mean, std):
    x = (imgs.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def _lora(torch, model, rank: int, alpha: float, init: str = "rank"):
    """init "rank": A ~ N(0, 1/rank^2) (Amendment 16 as declared); "kaiming": the PEFT library's
    default, kaiming-uniform A (a = sqrt 5) and zero B (Amendment 17)."""
    import math

    nn = torch.nn

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = nn.Parameter(torch.randn(rank, base.in_features) * (1.0 / rank))
            if init == "kaiming":
                nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
            self.b = nn.Parameter(torch.zeros(base.out_features, rank))
            self.scale = alpha / rank

        def forward(self, x):
            return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale

    for p_ in model.parameters():
        p_.requires_grad_(False)
    for blk in model.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv)
    return model


def _feat(model, x):
    import torch

    f = model.forward_features(x)
    return torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], dim=1)


def train_backbone(kind: str, X: np.ndarray, y: np.ndarray, cfg: dict, seed: int, device: str = "cpu") -> tuple:
    """Train LoRA or full fine-tuning (+ linear head); returns (predict_fn, trainable_params, seconds).
    device "cuda" is for Amendment 49; every earlier stage ran on the CPU (the default)."""
    import torch

    from .features import IMAGENET_MEAN, IMAGENET_STD, load_backbone

    torch.manual_seed(seed)
    model = load_backbone("dinov2_vits14").to(device).train()
    if kind == "lora":
        model = _lora(torch, model, cfg["lora_rank"], cfg["lora_alpha"], cfg.get("lora_init", "rank"))
    head = torch.nn.Linear(768, 2).to(device)
    groups = [{"params": list(head.parameters()), "lr": cfg["head_lr"]}]
    bb = [p_ for p_ in model.parameters() if p_.requires_grad]
    groups.append({"params": bb, "lr": cfg["lora_lr"] if kind == "lora" else cfg["full_lr"]})
    n_train = sum(p_.numel() for g in groups for p_ in g["params"])
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    w = torch.tensor(
        [len(y) / (2 * max((y == 0).sum(), 1)), len(y) / (2 * max((y == 1).sum(), 1))], dtype=torch.float32
    )
    lossf = torch.nn.CrossEntropyLoss(weight=w.to(device))
    rng = np.random.default_rng([1617, seed])
    t0 = time.process_time()
    w0 = time.perf_counter()
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(y))
        for i in range(0, len(order), cfg["batch_size"]):
            idx = order[i : i + cfg["batch_size"]]
            xb = _tensor(torch, X[idx], IMAGENET_MEAN, IMAGENET_STD).to(device)
            loss = lossf(head(_feat(model, xb)), torch.from_numpy(y[idx]).long().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    secs = {"cpu_seconds": time.process_time() - t0, "wall_seconds": time.perf_counter() - w0}
    model.eval()

    def predict(imgs: np.ndarray) -> np.ndarray:
        out = []
        with torch.inference_mode():
            for i in range(0, len(imgs), 64):
                z = head(_feat(model, _tensor(torch, imgs[i : i + 64], IMAGENET_MEAN, IMAGENET_STD).to(device)))
                out.append(torch.softmax(z, 1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    return predict, n_train, secs


def frozen_features(imgs: np.ndarray) -> tuple[np.ndarray, float]:
    import torch

    from .features import embed, load_backbone

    torch.set_grad_enabled(False)
    m = load_backbone("dinov2_vits14")
    w0 = time.perf_counter()
    F = embed(m, "dinov2_vits14", imgs)
    torch.set_grad_enabled(True)
    return F, (time.perf_counter() - w0) * 1000 / len(imgs)


def fit_head(F: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.process_time()
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed))
    clf.fit(F, y)
    return clf, time.process_time() - t0


def zeroshot(imgs: np.ndarray, cats: np.ndarray) -> tuple[np.ndarray, float]:
    import open_clip
    import torch

    from .features import CLIP_MEAN, CLIP_STD

    m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    m.eval()
    with torch.inference_mode():
        text = {}
        for c in np.unique(cats):
            emb = []
            for prompts in (NORMAL, ANOMALOUS):
                t = m.encode_text(tok([q.format(PRETTY_CAT.get(c, c)) for q in prompts]))
                t = t / t.norm(dim=-1, keepdim=True)
                emb.append(t.mean(0))
            e = torch.stack(emb)
            text[c] = e / e.norm(dim=-1, keepdim=True)
        w0 = time.perf_counter()
        out = np.empty(len(imgs), np.float32)
        for i in range(0, len(imgs), 64):
            z = m.encode_image(_tensor(torch, imgs[i : i + 64], CLIP_MEAN, CLIP_STD))
            z = z / z.norm(dim=-1, keepdim=True)
            for j in range(len(z)):
                out[i + j] = torch.softmax(100.0 * z[j] @ text[cats[i + j]].T, 0)[1].item()
        ms = (time.perf_counter() - w0) * 1000 / len(imgs)
    return out, ms


def _infer_ms(predict, imgs: np.ndarray) -> float:
    w0 = time.perf_counter()
    predict(imgs)
    return (time.perf_counter() - w0) * 1000 / len(imgs)


# ---------------------------------------------------------------- one job


def run(seed: int, shift: str, smoke: bool = False, config: str | None = None) -> dict:
    """One seed and shift. config None: Amendment 16 as declared. config "<name>": Amendment 17, the
    recipe from params amendment17.grid[name] for LoRA and full fine-tuning (no zero-shot); config
    "chosen": LoRA and full fine-tuning each with the grid entry chosen on the practice seeds."""
    import torch

    from .features import shifted_images

    torch.set_num_threads(os.cpu_count() or 2)
    p = load_params()
    cfg = dict(p["amendment16"])
    a17 = p.get("amendment17", {})
    recipes = {"lora": dict(cfg), "full": dict(cfg)}
    if config == "chosen":
        for kind in recipes:
            recipes[kind].update(a17["grid"][a17["chosen"][kind]])
    elif config:
        for kind in recipes:
            recipes[kind].update(a17["grid"][config])
    if smoke:
        cfg.update({"epochs": 1, "n_adapt": 40})
        for r in recipes.values():
            r.update({"epochs": 1})
    man = pd.read_csv(path(p["data"]["processed_dir"], "manifest.csv"))
    y = man["label"].to_numpy().astype(int)
    ids = man["id"].astype(str).tolist()
    cats = man["category"].to_numpy()
    split = split_column(seed)
    tr, te, pool = (np.flatnonzero(split == s) for s in ("train", "test", "stream"))
    if smoke:
        rng = np.random.default_rng(0)
        tr, te = np.sort(rng.choice(tr, 120, replace=False)), np.sort(rng.choice(te, 80, replace=False))
    ad = adaptation_set(y, pool, cfg["n_adapt"], seed)
    images = np.load(path(p["data"]["processed_dir"], "images.npy"), mmap_mode="r")

    def imgs(idx, variant):
        return shifted_images(np.asarray(images[idx]), [ids[i] for i in idx], variant, p["shifts"])

    I_tr, I_ad = imgs(tr, "clean"), imgs(ad, shift)
    I_te = {"clean": imgs(te, "clean"), "shifted": imgs(te, shift)}
    X_adapt = np.concatenate([I_tr, I_ad])
    y_adapt = np.concatenate([y[tr], y[ad]])
    yt = y[te]
    res: dict = {
        "seed": seed,
        "shift": shift,
        "config": config,
        "recipes": None if config is None else recipes,
        "n_train": len(tr),
        "n_adapt": len(ad),
        "n_test": len(te),
        "methods": {},
    }

    def score(name, prob_fn, n_params, train_secs, infer_ms, artifact_mb):
        r = {
            "trainable_params": int(n_params),
            **train_secs,
            "infer_ms_per_image": round(infer_ms, 2),
            "artifact_mb": round(artifact_mb, 3),
        }
        for k, imgs_k in I_te.items():
            s = prob_fn(k, imgs_k)
            r[f"ba_{k}"] = round(balanced_accuracy(yt, (s >= 0.5).astype(int)), 4)
            r[f"auroc_{k}"] = round(auroc(yt, s), 4)
        res["methods"][name] = r
        print(name, {k: v for k, v in r.items() if k.startswith(("ba_", "auroc_", "cpu"))}, flush=True)

    # frozen features: computed once (their cost is reported as inference)
    F_tr, ms_feat = frozen_features(I_tr)
    F_ad, _ = frozen_features(I_ad)
    F_te = {k: frozen_features(v)[0] for k, v in I_te.items()}
    for name, (Fx, yx) in {"static": (F_tr, y[tr]), "refit": (np.concatenate([F_tr, F_ad]), y_adapt)}.items():
        clf, secs = fit_head(Fx, yx, seed)
        lr = clf[-1]
        score(
            name,
            lambda k, _I, clf=clf: clf.predict_proba(F_te[k])[:, 1],
            lr.coef_.size + lr.intercept_.size,
            {"cpu_seconds": secs, "wall_seconds": secs},
            ms_feat,
            (lr.coef_.size + lr.intercept_.size + 2 * Fx.shape[1]) * 8 / 1e6,
        )
    for kind in ("lora", "full"):
        pred, n_params, secs = train_backbone(kind, X_adapt, y_adapt, recipes[kind], seed)
        cache = {k: pred(v) for k, v in I_te.items()}
        mb = n_params * 4 / 1e6  # what a new version adds to the registry
        score(kind, lambda k, _I, cache=cache: cache[k], n_params, secs, _infer_ms(pred, I_te["clean"][:64]), mb)
    if config is not None:
        res["runner"] = {"cpus": os.cpu_count(), "torch": torch.__version__}
        return res
    zs = {}
    zms = 0.0
    for k, v in I_te.items():
        zs[k], zms = zeroshot(v, cats[te])
    score("zeroshot", lambda k, _I: zs[k], 0, {"cpu_seconds": 0.0, "wall_seconds": 0.0}, zms, 0.0)
    res["runner"] = {"cpus": os.cpu_count(), "torch": torch.__version__}
    return res


# ---------------------------------------------------------------- analysis


def main() -> None:
    p = load_params()
    a = p["amendment16"]
    rows = []
    for f in sorted(path("results", "amendment16", "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if r["seed"] not in a["seeds"] or r["shift"] not in a["shifts"]:
            continue
        for m, v in r["methods"].items():
            rows.append({"seed": r["seed"], "shift": r["shift"], "method": m, **v})
    df = pd.DataFrame(rows)
    res: dict = {"declared_in": "docs/AMENDMENT_16.md", "seeds": a["seeds"], "shifts": a["shifts"], "n_units": 0}
    if df.empty:
        path("results", "amendment16", "analysis.json").write_text(json.dumps(res, indent=2))
        return
    units = df.groupby(["seed", "shift"]).method.nunique()
    keep = units[units == len(METHODS)].index
    df = df.set_index(["seed", "shift"]).loc[keep].reset_index()
    res["n_units"] = len(keep)
    summ = df.groupby("method")[
        [
            "ba_clean",
            "ba_shifted",
            "auroc_clean",
            "auroc_shifted",
            "cpu_seconds",
            "wall_seconds",
            "infer_ms_per_image",
            "trainable_params",
            "artifact_mb",
        ]
    ].mean()
    res["by_method"] = {m: {k: round(float(v), 4) for k, v in summ.loc[m].items()} for m in METHODS if m in summ.index}
    res["by_shift"] = {
        s: {m: round(float(g[g.method == m].ba_shifted.mean()), 4) for m in METHODS} for s, g in df.groupby("shift")
    }
    piv = df.pivot_table(index=["seed", "shift"], columns="method", values="ba_shifted")
    from scipy import stats

    fam = []
    rng = np.random.default_rng(16)
    for a_, b_ in (("refit", "static"), ("lora", "refit"), ("full", "refit"), ("zeroshot", "static")):
        d = (piv[a_] - piv[b_]).to_numpy()
        boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        fam.append(
            {
                "a": a_,
                "b": b_,
                "mean_diff_ba_shifted": round(float(d.mean()), 4),
                "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
                "units_a_better": int((d > 0).sum()),
                "n_units": len(d),
                "p_value": pv,
            }
        )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
    res["family_P"] = fam
    gap = {r["a"]: r for r in fam if r["b"] == "refit"}
    res["refit_enough"] = bool(all(gap[k]["ci95"][1] <= a["enough_margin"] for k in ("lora", "full")))
    cost = res["by_method"]
    res["compute_ratio_vs_refit"] = {
        k: round(cost[k]["cpu_seconds"] / max(cost["refit"]["cpu_seconds"], 1e-9), 1) for k in ("lora", "full")
    }
    res["complete"] = res["n_units"] == len(a["seeds"]) * len(a["shifts"])
    path("results", "amendment16", "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_AMENDMENT_16.md").write_text(report(res))
    print(json.dumps({k: res[k] for k in ("n_units", "refit_enough", "compute_ratio_vs_refit")}), json.dumps(fam))


def report(res: dict) -> str:
    names = {
        "static": "Frozen, no adaptation",
        "refit": "Frozen, head refitted (ShiftGuard)",
        "lora": "LoRA rank 8",
        "full": "Full fine-tuning",
        "zeroshot": "CLIP zero-shot prompts",
    }
    L = [
        "# Amendment 16 results (generated by `python -m shiftguard.adaptation`)",
        "",
        f"Declared in docs/AMENDMENT_16.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; shifts {', '.join(res['shifts'])};",
        f"{res['n_units']} seed-shift units, every method on the same CPU runner within a unit. Balanced accuracy (BA) at",
        "threshold 0.5 and AUROC on the held-out test split, clean and shifted; mean over units.",
        "",
        "| Method | BA clean | BA shifted | AUROC shifted | Trainable parameters | Training CPU s | Inference ms/image | New version adds (MB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, v in res["by_method"].items():
        L.append(
            f"| {names[m]} | {v['ba_clean']:.3f} | {v['ba_shifted']:.3f} | {v['auroc_shifted']:.3f} | {int(v['trainable_params']):,} | "
            f"{v['cpu_seconds']:.1f} | {v['infer_ms_per_image']:.1f} | {v['artifact_mb']:.3f} |"
        )
    L += [
        "",
        "## Family P: BA on the shifted test split, paired over units (Wilcoxon, two-sided, Holm)",
        "",
        "| Comparison | Mean difference | 95% CI | Units first better | Holm p |",
        "|---|---|---|---|---|",
    ]
    for r in res["family_P"]:
        L.append(
            f"| {r['a']} - {r['b']} | {r['mean_diff_ba_shifted']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['units_a_better']}/{r['n_units']} | {r['p_holm']:.3f} |"
        )
    L += [
        "",
        f"- Declared rule: the frozen refit is enough if the upper 95% CI of (LoRA - refit) and of (full - refit) is at most the margin: **{'yes' if res['refit_enough'] else 'no'}**.",
        f"- Training compute relative to the refit: LoRA {res['compute_ratio_vs_refit']['lora']}x, full fine-tuning {res['compute_ratio_vs_refit']['full']}x.",
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Amendment 17


def _a17_runs(seeds, config=None) -> pd.DataFrame:
    rows = []
    for f in sorted(path("results", "amendment17", "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if r["seed"] not in seeds or (config and r["config"] != config):
            continue
        for m, v in r["methods"].items():
            rows.append({"seed": r["seed"], "shift": r["shift"], "config": r["config"], "method": m, **v})
    return pd.DataFrame(rows)


def design17() -> dict:
    """Choose, separately for LoRA and full fine-tuning, the grid recipe with the highest mean
    shifted-split BA over the practice seeds and both shifts (ties: the first in grid order)."""
    a = load_params()["amendment17"]
    df = _a17_runs(a["design_seeds"])
    out: dict = {"design_seeds": a["design_seeds"], "mean_ba_shifted": {}, "chosen": {}}
    for kind in ("lora", "full"):
        g = df[df.method == kind].groupby("config").ba_shifted.agg(["mean", "count"])
        out["mean_ba_shifted"][kind] = {k: round(float(v), 4) for k, v in g["mean"].items()}
        out["chosen"][kind] = max(a["grid"], key=lambda c: (g["mean"].get(c, -1), -list(a["grid"]).index(c)))
    out["refit_mean_ba_shifted"] = round(float(df[df.method == "refit"].ba_shifted.mean()), 4)
    path("results", "amendment17", "design.json").write_text(json.dumps(out, indent=2))
    return out


def main17() -> None:
    from scipy import stats

    p = load_params()
    a = p["amendment17"]
    df = _a17_runs(a["seeds"], "chosen")
    res: dict = {"declared_in": "docs/AMENDMENT_17.md", "seeds": a["seeds"], "chosen": a.get("chosen"), "n_units": 0}
    if not df.empty:
        piv = df.pivot_table(index=["seed", "shift"], columns="method", values="ba_shifted").dropna()
        res["n_units"] = len(piv)
        cols = [
            "ba_clean",
            "ba_shifted",
            "auroc_shifted",
            "cpu_seconds",
            "infer_ms_per_image",
            "trainable_params",
            "artifact_mb",
        ]
        summ = df.groupby("method")[cols].mean()
        res["by_method"] = {m: {k: round(float(v), 4) for k, v in summ.loc[m].items()} for m in summ.index}
        rng = np.random.default_rng(17)
        fam = []
        for k in ("lora", "full"):
            d = (piv[k] - piv["refit"]).to_numpy()
            boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
            fam.append(
                {
                    "a": k,
                    "b": "refit",
                    "mean_diff_ba_shifted": round(float(d.mean()), 4),
                    "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
                    "units_a_better": int((d > 0).sum()),
                    "n_units": len(d),
                    "p_value": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                }
            )
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
        res["family_Q"] = fam
        res["refit_enough"] = bool(all(r["ci95"][1] <= p["amendment16"]["enough_margin"] for r in fam))
        res["compute_ratio_vs_refit"] = {
            k: round(res["by_method"][k]["cpu_seconds"] / max(res["by_method"]["refit"]["cpu_seconds"], 1e-9), 1)
            for k in ("lora", "full")
        }
    res["complete"] = res["n_units"] == len(a["seeds"]) * len(a["shifts"])
    path("results", "amendment17", "analysis.json").write_text(json.dumps(res, indent=2))
    if res["n_units"]:
        names = {
            "static": "Frozen, no adaptation",
            "refit": "Frozen, head refitted (ShiftGuard)",
            "lora": "LoRA rank 8, recipe chosen on practice seeds",
            "full": "Full fine-tuning, recipe chosen on practice seeds",
        }
        L = [
            "# Amendment 17 results (generated by `python -m shiftguard.adaptation a17`)",
            "",
            f"Recipes chosen on practice seeds {a['design_seeds']} (LoRA: {a['chosen']['lora']}, full: {a['chosen']['full']}; `results/amendment17/design.json`)",
            f"and declared in docs/AMENDMENT_17.md before any run on seeds {a['seeds'][0]}-{a['seeds'][-1]}; {res['n_units']} seed-shift units.",
            "",
            "| Method | BA clean | BA shifted | AUROC shifted | Training CPU s | New version adds (MB) |",
            "|---|---|---|---|---|---|",
        ]
        for m, v in res["by_method"].items():
            L.append(
                f"| {names[m]} | {v['ba_clean']:.3f} | {v['ba_shifted']:.3f} | {v['auroc_shifted']:.3f} | {v['cpu_seconds']:.1f} | {v['artifact_mb']:.3f} |"
            )
        L += [
            "",
            "## Family Q: BA on the shifted split against the refit (Wilcoxon, two-sided, Holm)",
            "",
            "| Comparison | Mean difference | 95% CI | Units first better | Holm p |",
            "|---|---|---|---|---|",
        ]
        for r in res["family_Q"]:
            L.append(
                f"| {r['a']} - refit | {r['mean_diff_ba_shifted']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['units_a_better']}/{r['n_units']} | {r['p_holm']:.3f} |"
            )
        L += [
            "",
            f"- Declared rule (Amendment 16's, unchanged): the refit is enough: **{'yes' if res['refit_enough'] else 'no'}**.",
            f"- Training compute relative to the refit: LoRA {res['compute_ratio_vs_refit']['lora']}x, full {res['compute_ratio_vs_refit']['full']}x.",
        ]
        path("docs", "RESULTS_AMENDMENT_17.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: res.get(k) for k in ("n_units", "refit_enough", "compute_ratio_vs_refit", "family_Q")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--shift")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    if a.cmd == "run":
        out = run(a.seed, a.shift, a.smoke, a.config)
        sub = "amendment16" if a.config is None else "amendment17"
        d = Path(path("results", sub, "runs", "x")).parent
        tag = f"_{a.config}" if a.config else ""
        (d / f"{a.seed}_{a.shift}{tag}{'_smoke' if a.smoke else ''}.json").write_text(json.dumps(out, indent=2))
    elif a.cmd == "design17":
        print(json.dumps(design17(), indent=1))
    elif a.cmd == "a17":
        main17()
    else:
        main()
