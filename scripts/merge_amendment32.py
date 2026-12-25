"""Copy Amendment 32 (or, with the argument amendment33, Amendment 33) CSVs from the results branch into
results/<amendment>/<base>/<sub>/."""

import subprocess
import sys
from pathlib import Path


def main(amd: str = "amendment32") -> None:
    subprocess.run(["git", "fetch", "-q", "origin", f"{amd}-results"], check=True)
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", f"origin/{amd}-results"], capture_output=True, text=True
    )
    n = 0
    for f in filter(None, ls.stdout.split("\0")):
        part, name = f.split("/", 1)
        if not name.endswith(".csv"):
            continue
        base = part.split("_", 1)[0]
        sub = "design" if part.endswith("_design") else "runs_b" if part.endswith("_rep") else "runs"
        d = Path("results", amd, base, sub)
        d.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "show", f"origin/{amd}-results:{f}"], capture_output=True, check=True)
        (d / name).write_bytes(blob.stdout)
        n += 1
    print(n, "files")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "amendment32")
