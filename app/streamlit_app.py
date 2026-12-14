"""ShiftGuard-FM operations console (Streamlit).

Tabs: Inspect an image (via the FastAPI service), Replay a scenario (recorded controller
traces), Model registry (promotion / block / rollback log), Monitoring (Evidently reports),
Results (offline and stream experiment tables).

Run:  API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(page_title="ShiftGuard-FM console", layout="wide")


def results_dir() -> Path:
    return ROOT / "results" / "stream"


st.title("ShiftGuard-FM: industrial inspection console")
try:
    info = requests.get(f"{API}/model", timeout=3).json()
    st.caption(f"Serving {info['version']} ({info['backbone']}) from {info['source']} · API {API}")
except requests.RequestException:
    info = None
    st.warning(f"The inspection API at {API} is not reachable. Start it with `make serve` or `docker compose up`.")

inspect_tab, replay_tab, registry_tab, monitor_tab, results_tab = st.tabs(
    ["Inspect", "Scenario replay", "Model registry", "Monitoring", "Results"]
)

with inspect_tab:
    st.subheader("Inspect a product image")
    up = st.file_uploader("Upload a VisA-style image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        st.image(up, width=300)
        if info:
            resp = requests.post(f"{API}/predict", files={"file": (up.name, up.getvalue())}, timeout=120)
            if not resp.ok:
                st.error(f"The API returned {resp.status_code}: {resp.text[:300]}")
                st.stop()
            r = resp.json()
            colour = {"defect": "red", "normal": "green", "review": "orange"}[r["decision"]]
            st.markdown(f"### Decision: :{colour}[{r['decision'].upper()}]")
            st.write(f"P(defect) = {r['p_defect']:.3f} · model {r['model_version']} · {r['latency_ms']} ms")
            st.caption(
                "Images close to the decision threshold are routed to human review instead of being auto-decided."
            )

with replay_tab:
    st.subheader("Replay a production scenario")
    tf = results_dir() / "stream_traces.json"
    if tf.exists():
        traces = json.loads(tf.read_text())
        keys = [k.split("|") for k in traces]
        c1, c2, c3 = st.columns(3)
        seed = c1.selectbox("Seed", sorted({k[0] for k in keys}))
        scenario = c2.selectbox("Scenario", list(dict.fromkeys(k[1] for k in keys)))
        policies = list(dict.fromkeys(k[2] for k in keys))
        chosen = c3.multiselect("Policies", policies, default=["static", "drift_only", "shiftguard"])
        frames = []
        for pol in chosen:
            df = pd.DataFrame(traces[f"{seed}|{scenario}|{pol}"])
            df["policy"] = pol
            frames.append(df)
        if frames:
            all_df = pd.concat(frames)
            st.markdown(
                "**Oracle balanced accuracy of the deployed model per batch** (scored on the held-out test split; policies never see it)"
            )
            st.line_chart(all_df.pivot(index="t", columns="policy", values="oracle_ba"))
            sg = all_df[all_df.policy == chosen[-1]][
                [
                    "t",
                    "variant",
                    "defect_rate",
                    "drift_share",
                    "verified_ba",
                    "perf_degraded",
                    "prevalence_shift",
                    "rule",
                    "action",
                    "model",
                ]
            ]
            st.markdown(f"**Controller log: {chosen[-1]}**")
            st.dataframe(sg, hide_index=True, use_container_width=True)
    else:
        st.info("Run `dvc repro` to produce the scenario traces.")
    if info:
        st.markdown("**Decision table** (served by the API)")
        st.dataframe(pd.DataFrame(requests.get(f"{API}/controller/table", timeout=3).json()), hide_index=True)

with registry_tab:
    st.subheader("Champion / candidate history")
    rl = ROOT / "results" / "registry_log.json"
    if rl.exists():
        reg = json.loads(rl.read_text())
        st.write(
            f"Registered model **{reg['model_name']}**, current `champion` = version {reg['final_champion_version']}"
        )
        rows = []
        for e in reg["events"]:
            g = e.get("gate") or {}
            rows.append(
                {
                    "batch": e.get("t"),
                    "event": e["event"],
                    "model": e.get("model", e.get("to")),
                    "registry version": e.get("registry_version"),
                    "gate checks": ", ".join(f"{k}={v}" for k, v in g.get("checks", {}).items()),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with monitor_tab:
    st.subheader("Evidently reports")
    rep = sorted((ROOT / "reports" / "evidently").glob("*.html"))
    if rep:
        pick = st.selectbox("Report", [r.name for r in rep])
        components.html((ROOT / "reports" / "evidently" / pick).read_text(), height=900, scrolling=True)
    ms = ROOT / "results" / "monitoring_summary.json"
    if ms.exists():
        st.json(json.loads(ms.read_text()))

with results_tab:
    conf = ROOT / "results" / "confirmatory.json"
    if conf.exists():
        c = json.loads(conf.read_text())
        st.subheader(f"Pre-registered confirmatory result ({len(c['seeds'])} new seeds, {len(c['suite'])} scenarios)")
        rows = [{"role": "primary", **c["primary"]}] + [{"role": "secondary", **r} for r in c["secondary"]]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)
    st.subheader("Offline baselines (test split, mean over the confirmatory seeds)")
    off = ROOT / "results" / "offline_summary.csv"
    if off.exists():
        st.dataframe(pd.read_csv(off).round(3), hide_index=True, use_container_width=True)
    st.subheader("Stream experiments (mean over the confirmatory seeds)")
    ss = results_dir() / "stream_summary.csv"
    if ss.exists():
        st.dataframe(pd.read_csv(ss).round(3), hide_index=True, use_container_width=True)
