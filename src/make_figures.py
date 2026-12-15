"""Redraw the report figures from stored results. Read-only on results/: it loads the panel metrics,
the stored basis JSON and the stored analysis JSON, calls analysis.figures() into a temporary directory
and copies the requested PDFs to --out. It does not recompute or write any analysis JSON.

    python src/make_figures.py --out report/figures --only fig_signatures fig_signatures_style fig_h4 fig_scree
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import analysis as A
import basis as Bm
import envs as E

ROOT = Path(__file__).resolve().parent.parent
ALL = ["fig_signatures", "fig_signatures_style", "fig_scree", "fig_h3", "fig_h4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(ROOT / "results/pb/panel"))
    ap.add_argument("--basis", default=str(ROOT / "results/pb/basis_safety/basis.json"))
    ap.add_argument("--analysis", default=str(ROOT / "results/pb/analysis_safety/analysis.json"))
    ap.add_argument("--pool", nargs="+", default=E.SAFETY_POOL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="+", default=ALL, choices=ALL, help="figures to copy to --out")
    a = ap.parse_args()
    st = Bm.Study(Path(a.panel), pool=a.pool)
    bj = json.load(open(a.basis))
    res = json.load(open(a.analysis))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        A.figures(st, bj, res, Path(tmp))
        for name in a.only:
            f = Path(tmp) / f"{name}.pdf"
            if f.exists():
                shutil.copyfile(f, out / f.name)
                print("wrote", out / f.name)
            else:
                print("not drawn:", name)


if __name__ == "__main__":
    main()
