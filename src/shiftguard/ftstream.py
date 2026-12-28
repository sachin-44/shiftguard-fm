"""Amendment 49 (docs/AMENDMENT_49.md): the update decision when the candidate is a fully fine-tuned
image model, not a head refitted on frozen features. Declared before any run; needs a GPU for the
full runs (a CPU rehearsal runs with --smoke).

Two steps, so that the GPU does only the training:

1. `generate` (GPU): for one M2AD world, category and seed, build the stream exactly as Amendment 45's
   lag-1 protocol does (inspect_stream periods and scene split; the first period's training images
   split 60/20/20 into fit, calibration and golden), buy `s` training labels from each new period, and
   train one candidate per period on the fit images plus every label bought so far, in two ways:
   a DINOv2 ViT-S/14 fully fine-tuned with a linear head (Amendment 17's chosen recipe), and the usual
   logistic head on its frozen features. Save every candidate's raw score on every image of the
   category (results/amendment49/probs/<world>_<category>_<seed>.npz).
2. `decide` (CPU): from those scores, calibrate each candidate on the calibration images (Platt, and a
   balanced-accuracy threshold), then run never update, always update, our rule and price-aware
   DISCERN (both through the shipped update_check library, misses at ten false alarms) and the
   hindsight oracle, with Amendment 45's costs, for both candidate kinds.

Differences from the harness, the same for every policy and both kinds: every policy sees the same
candidate sequence (trained on the `s` labels bought each period); labels a check buys are used for the
check only; "always update" pays the same `s` labels per period."""

from __future__ import annotations

import argparse
import json
import time
import zipfile

import numpy as np
import pandas as pd

from .config import load_params, path

WORLDS = {"a35_m2ad_light": "illumination", "a35_m2ad_view": "view"}
SPLIT_SEED = 3535  # inspect_stream's scene split


def manifest(p: dict) -> pd.DataFrame:
    """Every annotated M2AD image with the columns inspect_stream uses, from the official annotation."""
    from pathlib import Path

    from . import m2ad

    rows = [m2ad._row(e) for e in m2ad.annotations(p, Path("/tmp/m2ad_dl"))]
    man = pd.DataFrame(rows).sort_values("id", kind="stable").reset_index(drop=True)
    scenes = np.array(sorted(man["scene"].unique()))
    rng = np.random.default_rng(SPLIT_SEED)
    test_scenes = set(rng.choice(scenes, int(round(0.3 * len(scenes))), replace=False))
    man["split"] = np.where(man["scene"].isin(test_scenes), "test", "train")
    for world, col in WORLDS.items():
        levels = sorted(man[col].unique())
        man[f"bucket_{world}"] = man[col].map({v: i + 1 for i, v in enumerate(levels)})
    return man


def images(p: dict, cat: str, ids: list[str]) -> np.ndarray:
    from huggingface_hub import HfFileSystem

    from . import m2ad

    c, size = m2ad.cfg(p), p["data"]["image_size"]
    want = {i + ".png": k for k, i in enumerate(ids)}
    out = np.zeros((len(ids), size, size, 3), np.uint8)
    seen = 0
    url = f"datasets/{c['repo_id']}@{c['revision']}/{cat}.zip"
    with HfFileSystem().open(url, "rb", block_size=64 << 20, cache_type="readahead") as fh, zipfile.ZipFile(fh) as z:
        for info in sorted((i for i in z.infolist() if i.filename in want), key=lambda i: i.header_offset):
            out[want[info.filename]] = m2ad._decode(z.read(info), size)
            seen += 1
    if seen != len(ids):
        raise SystemExit(f"{cat}: {seen} of {len(ids)} images found")
    return out


def _split(rng, idx, y, fracs):
    out = {k: [] for k in fracs}
    for c in (0, 1):
        ii = rng.permutation(idx[y[idx] == c])
        cuts = np.cumsum([int(round(f * len(ii))) for f in fracs.values()])[:-1]
        for k, part in zip(fracs, np.split(ii, cuts), strict=True):
            out[k].append(part)
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def plan(man: pd.DataFrame, world: str, cat: str, seed: int, s: int, first: int, last: int, per_bucket=None):
    """The stream's items and the labels bought each period (fixed before any model is trained)."""
    m = man[man["category"] == cat].reset_index(drop=True)
    rng = np.random.default_rng([4949, seed, sorted(man["category"].unique()).index(cat)])
    if per_bucket:  # CPU rehearsal: a small stratified sample of each period and split
        keep = []
        for _, g in m.groupby([f"bucket_{world}", "split"]):
            keep.extend(rng.choice(g.index.to_numpy(), min(per_bucket, len(g)), replace=False))
        m = m.loc[sorted(keep)].reset_index(drop=True)
    y, b, sp = m["label"].to_numpy().astype(int), m[f"bucket_{world}"].to_numpy(), m["split"].to_numpy()
    base = _split(rng, np.nonzero((b == first) & (sp == "train"))[0], y, {"fit": 0.6, "cal": 0.2, "golden": 0.2})
    bought = {}
    for t in range(first + 2, last + 1):  # a candidate at period t uses labels from period t-1 (lag 1)
        pool = np.nonzero((b == t - 1) & (sp == "train"))[0]
        bought[t] = np.sort(rng.choice(pool, min(s, len(pool)), replace=False))
    return m, y, b, sp, base, bought


def generate(world: str, cat: str, seed: int, device: str = "cuda", smoke: bool = False) -> None:
    from .adaptation import train_backbone
    from .features import embed, load_backbone
    from .model import fit_head

    p = load_params()
    a = p["amendment49"]
    s = a["smoke_s"] if smoke else a["s"]
    man = manifest(p)
    wb = a["worlds"][world]
    m, y, b, sp, base, bought = plan(
        man, world, cat, seed, s, wb["first_bucket"], wb["last_bucket"], a["smoke_per_bucket"] if smoke else None
    )
    imgs = images(p, cat, m["id"].tolist())
    t0 = time.perf_counter()
    F = embed(load_backbone("dinov2_vits14", device=device), "dinov2_vits14", imgs, device)
    t_embed = time.perf_counter() - t0
    grid, chosen = p["amendment17"]["grid"], p["amendment17"]["chosen"]
    ft_cfg = {**p["amendment16"], **grid[chosen["full"]]}
    lo_cfg = {**p["amendment16"], **grid[chosen["lora"]]}  # addendum of 29 Dec: Amendment 17's chosen LoRA
    if smoke:
        ft_cfg["epochs"] = lo_cfg["epochs"] = 1
    steps = [wb["first_bucket"]] + sorted(bought)
    P_ft, P_fz, P_lo, secs, secs_lo = [], [], [], [], []
    rows = base["fit"]
    for t in steps:
        if t in bought:
            rows = np.r_[rows, bought[t]]
        w0 = time.perf_counter()
        predict, _, _ = train_backbone("full", imgs[rows], y[rows], ft_cfg, seed + t, device)
        P_ft.append(predict(imgs).astype(np.float32))
        secs.append(time.perf_counter() - w0)
        w0 = time.perf_counter()
        predict, _, _ = train_backbone("lora", imgs[rows], y[rows], lo_cfg, seed + t, device)
        P_lo.append(predict(imgs).astype(np.float32))
        secs_lo.append(time.perf_counter() - w0)
        head = fit_head(F[rows], y[rows], p["model"]["pca_components"], p["model"]["C"], seed + t)
        P_fz.append(head.predict_proba(F)[:, 1].astype(np.float32))
        print(
            f"{world} {cat} {seed} t={t}: {len(rows)} training images, full {secs[-1]:.0f}s, lora {secs_lo[-1]:.0f}s",
            flush=True,
        )
    out = path("results", "amendment49", "smoke" if smoke else "probs", "x").parent
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{world}_{cat}_{seed}.npz",
        y=y,
        b=b,
        test=(sp == "test"),
        fit=base["fit"],
        cal=base["cal"],
        steps=np.array(steps),
        bought=np.array([bought.get(t, np.array([], int)) for t in steps], dtype=object),
        P_ft=np.stack(P_ft),
        P_fz=np.stack(P_fz),
        P_lora=np.stack(P_lo),
        seconds=np.array(secs),
        seconds_lora=np.array(secs_lo),
        embed_seconds=np.array([t_embed]),
        n_images=np.array([len(m)]),
    )


class _Model:
    """A candidate's calibrated decisions: Platt scaling and a balanced-accuracy threshold on the
    calibration images, as calibrated_deployable does."""

    def __init__(self, raw: np.ndarray, y: np.ndarray, cal: np.ndarray):
        from sklearn.linear_model import LogisticRegression

        from .model import youden_threshold

        z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / np.clip(1 - raw, 1e-6, 1))[:, None]
        lr = LogisticRegression().fit(z[cal], y[cal])
        self.p = lr.predict_proba(z)[:, 1]
        self.thr = youden_threshold(y[cal], self.p[cal])
        self.says = self.p >= self.thr


def _period_cost(model: _Model, idx, y, wm, wf, horizon):
    pred, yt = model.says[idx], y[idx].astype(bool)
    fn, fp = float(np.mean(~pred & yt)), float(np.mean(pred & ~yt))
    tpr = float(np.mean(pred[yt])) if yt.any() else 1.0
    tnr = float(np.mean(~pred[~yt])) if (~yt).any() else 1.0
    return horizon * (wm * fn + wf * fp), 0.5 * (tpr + tnr)


def decide(f, kind: str, world: str, p: dict | None = None) -> pd.DataFrame:
    from .update_check import Prices, check

    p = p or load_params()
    a = p["amendment49"]
    z = np.load(f, allow_pickle=True)
    y, b, test, cal = z["y"], z["b"], z["test"], z["cal"]
    steps, bought = list(z["steps"]), list(z["bought"])
    P = z[f"P_{kind}"]
    models = [_Model(P[k], y, cal) for k in range(len(steps))]
    first, last = a["worlds"][world]["first_bucket"], a["worlds"][world]["last_bucket"]
    wm, wf, horizon = a["miss_weight"], a["fa_weight"], a["horizon_items"]
    price = p["costs"]["verified_label"]
    harm_price, margin = p["costs"]["harmful_update"], a["harm_margin"]
    prices = Prices(miss=wm, false_alarm=wf, label=price, harmful_update=harm_price)
    s = len(bought[1]) if len(bought) > 1 else 0
    cand_at = {t: k for k, t in enumerate(steps) if k > 0}
    rows = []

    def serve(policy, t, dep, prev, labels, deployed_new):
        idx = np.nonzero((b == t) & test)[0]
        c, ba = _period_cost(models[dep], idx, y, wm, wf, horizon)
        _, ba_prev = _period_cost(models[prev], idx, y, wm, wf, horizon)
        harmful = bool(deployed_new and ba < ba_prev - margin)
        cost = c + labels * price + harmful * harm_price
        # addendum of 29 Dec (safety endpoints): what this period's candidate would have done if promoted,
        # against the model serving before the decision, whether or not it was promoted
        cand = cand_at.get(t)
        if cand is None:
            cand_harmful = cand_useful = np.nan
        else:
            _, ba_c = _period_cost(models[cand], idx, y, wm, wf, horizon)
            cand_harmful, cand_useful = float(ba_c < ba_prev - margin), float(ba_c > ba_prev + margin)
        rows.append(
            {
                "period": t,
                "policy": policy,
                "cost": cost,
                "labels": labels,
                "harmful": harmful,
                "ba": ba,
                "decision": cand is not None,
                "promoted": bool(deployed_new),
                "cand_harmful": cand_harmful,
                "cand_useful": cand_useful,
            }
        )

    for policy in ("no_update", "always_update", "rule", "discern"):
        dep = 0
        for t in range(first + 1, last + 1):
            prev, labels, new = dep, 0, False
            if t in cand_at:
                k = cand_at[t]
                if policy == "always_update":
                    dep, labels, new = k, s, True
                elif policy in ("rule", "discern"):
                    labels = s
                    pool = np.setdiff1d(np.nonzero((b == t - 1) & ~test)[0], bought[k])
                    known: dict = {}
                    while True:
                        v = check(
                            models[dep].says[pool],
                            models[k].says[pool],
                            known,
                            prices=prices,
                            items_per_period=horizon,
                            periods_left=last - t + 1,
                            decisions=last - first - 1,
                            method="exact" if policy == "rule" else "discern",
                            seed=int(t),
                        )
                        if v.action != "label":
                            break
                        known.update({int(i): bool(y[pool[i]]) for i in v.next_to_label})
                    labels += len(known)
                    if v.action == "deploy":
                        dep, new = k, True
            serve(policy, t, dep, prev, labels, new)
    # hindsight oracle: the cheapest sequence of keeps and switches to each period's candidate
    best = {0: (0.0, [])}
    for t in range(first + 1, last + 1):
        nxt = {}
        for dep, (c0, path_) in best.items():
            opts = [(dep, 0, False)]
            if t in cand_at:
                opts.append((cand_at[t], s, True))
            for d2, lab, new in opts:
                idx = np.nonzero((b == t) & test)[0]
                c, ba = _period_cost(models[d2], idx, y, wm, wf, horizon)
                _, ba_prev = _period_cost(models[dep], idx, y, wm, wf, horizon)
                cost = c + lab * price + bool(new and ba < ba_prev - margin) * harm_price
                if d2 not in nxt or c0 + cost < nxt[d2][0]:
                    nxt[d2] = (c0 + cost, path_ + [(t, cost)])
        best = nxt
    for t, cost in min(best.values(), key=lambda v: v[0])[1]:
        rows.append({"period": t, "policy": "oracle", "cost": cost, "labels": np.nan, "harmful": np.nan, "ba": np.nan})
    out = pd.DataFrame(rows)
    out["kind"] = kind
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "decide"])
    ap.add_argument("--world", default="a35_m2ad_light")
    ap.add_argument("--category", default="Bird")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.world, a.category, a.seed, a.device, a.smoke)
    else:
        d = path("results", "amendment49", "smoke" if a.smoke else "probs", "x").parent
        fs = sorted(d.glob("*.npz"))
        res = pd.concat(
            [decide(f, k, "_".join(f.stem.split("_")[:3])).assign(stream=f.stem) for f in fs for k in ("ft", "fz")]
        )
        res.to_csv(d.parent / ("decide_smoke.csv" if a.smoke else "decide.csv"), index=False)
        summ = res.groupby(["kind", "policy"]).cost.sum().div(len(fs)).round(1)
        print(json.dumps({f"{k}/{pol}": v for (k, pol), v in summ.items()}, indent=1))


if __name__ == "__main__":
    main()
