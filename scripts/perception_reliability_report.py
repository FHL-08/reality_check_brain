"""Render the held-out candidate reliability diagram from frozen Round 4 counts."""

import argparse
import json
from pathlib import Path


def diagram(report):
    panels=[]
    for index,(split,name) in enumerate((("isaac","Isaac RTX"),("mujoco","Frozen MuJoCo"),("fresh","Fresh MuJoCo"))):
        bins=report[split]["reliability"]
        total=sum(b["n"] for b in bins)
        grid='<path d="M24 12V152H164 M24 82H164 M94 12V152" stroke="currentColor" fill="none" opacity=".28"/>'
        ideal='<path d="M24 152L164 12" stroke="currentColor" opacity=".6" stroke-dasharray="3 4"/>'
        dots=[]
        for b in bins:
            x,y=24+140*b["mean"],152-140*b["rate"]
            dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="var(--chart-{index+1},currentColor)"><title>n={b["n"]}: forecast {b["mean"]:.3f}, observed {b["rate"]:.3f}</title></circle>')
        panels.append(f'<section><b>{name}</b><svg role="img" aria-label="{name}: observed versus forecast" viewBox="0 0 185 174">{grid}{ideal}{"".join(dots)}<g font-size="11" fill="currentColor"><text x="8" y="16">1</text><text x="14" y="164">0</text><text x="161" y="166">1</text></g></svg><small>{total} candidates. Bin sizes: {", ".join(str(b["n"]) for b in bins)}.</small></section>')
    return ('<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<style>body{font-family:var(--font-sans,sans-serif)}main{display:flex;flex-wrap:wrap;gap:12px}section{flex:1 1 175px}svg{display:block;width:100%;height:174px}small{font-variant-numeric:tabular-nums}</style>'
            '<p>Probability of localization within 25 mm. Horizontal: predicted. Vertical: observed. Dotted line: perfect calibration.</p>'
            '<main>'+''.join(panels)+'</main>')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score",type=Path)
    args=parser.parse_args()
    print(diagram(json.loads(args.score.read_text())["report"]))
