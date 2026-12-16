"""Write fig_cost_terms.tex (stacked bars, positives up, negatives down) from ../tables/diag_cost_terms.dat.

Plain rectangles in a pgfplots axis, so stacking is exact: each term's bar starts where the
previous term of the same sign ended. Reviewed items are under 0.15 per run and left out.
"""
from pathlib import Path

here = Path(__file__).parent
rows = [ln.split() for ln in (here / "../tables/diag_cost_terms.dat").read_text().splitlines()]
head, data = rows[0], rows[1:]
terms = [("verified_labels", "green!50!black", "labels bought"),
         ("unnecessary_retrains", "orange!80", "unneeded retrains"),
         ("harmful_updates", "red!70", "harmful updates"),
         ("decision_errors", "blue!60", "decision errors")]
out = [r"\begin{tikzpicture}",
       r"\begin{axis}[width=\columnwidth, height=44mm, xmin=0.4, xmax=%d.6, ymin=-6, ymax=27," % len(data),
       r"  xtick={%s}, xticklabels={%s}," % (",".join(str(i + 1) for i in range(len(data))), ",".join(r[0] for r in data)),
       r"  x tick label style={rotate=40, anchor=east, font=\tiny}, tick label style={font=\scriptsize},",
       r"  ylabel={SG $-$ static, cost per run}, label style={font=\scriptsize},",
       r"  legend style={font=\tiny, at={(0.5,1.02)}, anchor=south, legend columns=4, draw=none, fill=none}]"]
for _, col, name in terms:
    out.append(r"\addlegendimage{area legend, fill=%s, draw=none}\addlegendentry{%s}" % (col, name))
out.append(r"\draw[gray] (axis cs:0.4,0) -- (axis cs:%d.6,0);" % len(data))
for i, r in enumerate(data, start=1):
    v = dict(zip(head, r))
    up = down = 0.0
    for key, col, _ in terms:
        x = float(v[key])
        if x == 0:
            continue
        lo, hi = (up, up + x) if x > 0 else (down + x, down)
        if x > 0:
            up += x
        else:
            down += x
        out.append(r"\fill[%s] (axis cs:%.2f,%.3f) rectangle (axis cs:%.2f,%.3f);" % (col, i - 0.3, lo, i + 0.3, hi))
out += [r"\end{axis}", r"\end{tikzpicture}"]
(here / "fig_cost_terms.tex").write_text("\n".join(out) + "\n")
