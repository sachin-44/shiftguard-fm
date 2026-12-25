"""Copy Amendment 32 CSVs from the amendment32-results branch into results/amendment32/<base>/<sub>/."""

import subprocess
from pathlib import Path


def main() -> None:
    subprocess.run(["git", "fetch", "-q", "origin", "amendment32-results"], check=True)
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", "origin/amendment32-results"], capture_output=True, text=True
    )
    n = 0
    for f in filter(None, ls.stdout.split("\0")):
        part, name = f.split("/", 1)
        if not name.endswith(".csv"):
            continue
        base = part.split("_", 1)[0]
        sub = "design" if part.endswith("_design") else "runs_b" if part.endswith("_rep") else "runs"
        d = Path("results", "amendment32", base, sub)
        d.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "show", f"origin/amendment32-results:{f}"], capture_output=True, check=True)
        (d / name).write_bytes(blob.stdout)
        n += 1
    print(n, "files")


if __name__ == "__main__":
    main()
