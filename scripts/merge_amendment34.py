"""Copy Amendment 34 and 35 CSVs from the amendment34-results branch into results/amendment34/<base>/<sub>/.
A folder is named <base>_<class>_<seed>[_design|_rep]; bases are matched by their known names."""

import subprocess
from pathlib import Path

BASES = (
    "amendment29",
    "amendment30",
    "amendment33",
    "a35_m2ad_light",
    "a35_m2ad_view",
    "a35_realiad",
    "a35_realiad_new",
    "a40_acs",
    "a40_arxiv",
    "a50_camit",
)


def main() -> None:
    subprocess.run(["git", "fetch", "-q", "origin", "amendment34-results"], check=True)
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", "origin/amendment34-results"], capture_output=True, text=True
    )
    n = 0
    for f in filter(None, ls.stdout.split("\0")):
        part, name = f.split("/", 1)
        if not name.endswith(".csv"):
            continue
        base = next(b for b in sorted(BASES, key=len, reverse=True) if part.startswith(b + "_"))
        tail = part.rsplit("_", 1)[-1]
        sens = part.split("_sens_", 1)[1] if "_sens_" in part else None
        for tag in (
            "_runs44",
            "_design44",
            "_design45",
            "_runs45",
            "_runs46",
            "_design47",
            "_runs47",
            "_runs48",
            "_killv",
        ):
            if tag in part:
                sens, tail = None, part[part.index(tag) + 1 :]
        if "_a41" in part:
            sens, tail = None, part[part.index("_a41") + 1 :]
        sub = (
            f"sens_{sens}"
            if sens
            else tail
            if tail.startswith(
                ("a41", "runs44", "design44", "design45", "runs45", "runs46", "design47", "runs47", "runs48", "killv")
            )
            else {
                "design": "design",
                "rep": "runs_b",
                "smoke": "smoke",
                "design39": "design39",
                "runs39": "runs39",
                "design42": "design42",
                "runs42": "runs42",
                "design43": "design43",
                "runs43": "runs43",
            }.get(tail, "runs")
        )
        d = Path("results", "amendment36" if "_MANYCLASS_" in part else "amendment34", base, sub)
        d.mkdir(parents=True, exist_ok=True)
        if (d / name).exists():  # results never change once published
            continue
        blob = subprocess.run(["git", "show", f"origin/amendment34-results:{f}"], capture_output=True, check=True)
        (d / name).write_bytes(blob.stdout)
        n += 1
    print(n, "files")


if __name__ == "__main__":
    main()
