"""Build the independent-evaluator dossier: Part A (docs/INDEPENDENT_EVALUATION.md) followed by the full
stage-by-stage evidence file (docs/EVALUATOR_REPORT.md from its section 1), as one Markdown file for pandoc.

  python scripts/build_evaluation_dossier.py /tmp/dossier.md
  pandoc /tmp/dossier.md -o dossier.pdf --toc ...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out: str) -> None:
    a = (ROOT / "docs/INDEPENDENT_EVALUATION.md").read_text()
    b = (ROOT / "docs/EVALUATOR_REPORT.md").read_text()
    b = b[b.index("## 1. Problem and fit to the course brief") :]
    text = a.rstrip() + "\n\n" + b
    # pdflatex-safe spellings of the few non-Latin-1 symbols used in the reports
    for k, v in {
        "−": "-",
        "≤": r"$\le$",
        "≥": r"$\ge$",
        "×": r"$\times$",
        "±": r"$\pm$",
        "≈": r"$\approx$",
        "α": r"$\alpha$",
        "β": r"$\beta$",
        "·": r"$\cdot$",
    }.items():
        text = text.replace(k, v)
    Path(out).write_text(text)


if __name__ == "__main__":
    main(sys.argv[1])
