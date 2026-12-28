"""Cross-check every headline number in the paper and the reports against the result files.

Each claim in docs/claims.yaml names a result file, a path to one number in it, how the number is
written, and the documents that state it. The script recomputes the written form from the file
and fails if it differs from the declared text, or if any listed document does not contain it.
Needs PyYAML only.

  python scripts/verify_claims.py            # exit code 1 on any mismatch

Path syntax: dotted keys; a list is entered with [key=value,key=value] (first match), e.g.
  dinov2_vits14.family[metric=operational_cost,a=sg_patience,b=static].mean_diff
A list is filtered to every match with {key=value} and counted with .len, e.g. the predictions that
held in a declared family: family_ZO{as_predicted=True}.len
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEL = re.compile(r"^(?P<key>[^\[]*)\[(?P<cond>[^\]]+)\]$")
ALL = re.compile(r"^(?P<key>[^{]*)\{(?P<cond>[^}]+)\}$")


def get(obj, dotted: str):
    for part in re.split(r"\.(?![^\[{]*[\]}])", dotted):
        m = ALL.match(part)
        if m:  # key{k=v,...}: every match, e.g. a family's held predictions, counted with .len
            obj = obj[m["key"]] if m["key"] else obj
            conds = dict(c.split("=", 1) for c in m["cond"].split(","))
            obj = [o for o in obj if all(str(o.get(k)) == v for k, v in conds.items())]
            continue
        if part == "len":
            obj = len(obj)
            continue
        m = SEL.match(part)
        if m:
            if m["key"]:
                obj = obj[m["key"]]
            conds = dict(c.split("=", 1) for c in m["cond"].split(","))
            obj = next(o for o in obj if all(str(o.get(k)) == v for k, v in conds.items()))
        else:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def normalise(text: str) -> str:
    """Make TeX, Markdown and Unicode spellings of a number comparable."""
    t = text.replace("−", "-").replace("$-$", "-").replace("$", "").replace("{,}", ",")
    t = t.replace("\\,", "").replace("\\%", "%")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # 1,040.6 -> 1040.6


def fmt(value, spec: str) -> str:
    if spec.startswith("abs:"):  # magnitude only, for prose such as "17.8 less" or "6.6 fewer"
        return fmt(abs(value), spec[4:])
    if spec == "p":  # p-values as written in the documents: three decimals, no leading zero
        return f"{value:.3f}"[1:] if value < 1 else "1.000"
    if spec == "p0":
        return f"{value:.3f}"
    return spec.format(value)


def main() -> int:
    claims = yaml.safe_load((ROOT / "docs" / "claims.yaml").read_text())
    cache: dict[str, dict] = {}
    docs: dict[str, str] = {}
    failures = 0
    for c in claims:
        src = cache.setdefault(c["file"], json.loads((ROOT / c["file"]).read_text()))
        try:
            got = fmt(get(src, c["path"]), c.get("fmt", "{:.1f}"))
        except (KeyError, StopIteration, IndexError) as e:
            print(f"FAIL {c['id']}: path {c['path']} not found in {c['file']} ({e!r})")
            failures += 1
            continue
        if got != str(c["text"]):
            print(f"FAIL {c['id']}: {c['file']}:{c['path']} gives {got}, documents say {c['text']}")
            failures += 1
        pat = re.compile(r"(?<![\d.])" + re.escape(str(c["text"])) + r"(?![\d])")
        for d in c.get("in", []):
            body = docs.setdefault(d, normalise((ROOT / d).read_text()))
            if not pat.search(body):
                print(f"FAIL {c['id']}: '{c['text']}' not found in {d}")
                failures += 1
    print(f"{len(claims)} claims checked, {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
