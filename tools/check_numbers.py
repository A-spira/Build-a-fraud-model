"""Check that the English translation of the NN documents kept every number.

For each translated file (or group of files), the numbers of the French
original (git tag ``fr-original``) are compared with the numbers of the current
English version, after normalising the number format:

- French ``0,1537`` -> ``0.1537``; French thousands ``11 337`` -> ``11337``;
- English thousands ``11,337`` -> ``11337``;
- signs are ignored (``−0,0187`` and ``-0.0187`` both give ``0.0187``), so a
  date ``10/12/2026`` and ``2026-12-10`` give the same set {10, 12, 2026}.

The comparison is on **sets** of distinct numbers (a concise rewrite may quote
a number fewer times). The only differences allowed are numbers added or
removed by points 1 to 5 of the second audit; each one is printed with its
justification. Numbers added that come from the new audit CSVs (``bootstrap_E5.csv``,
``bootstrap_D.csv``, the equal-epoch columns of ``E6_summary.csv``, and the
per-seed MLP CV PR-AUC of ``E7_selection.csv``) are justified automatically, at
any rounding from 1 to 4 decimals. The script exits with status 1 if any
difference is unjustified.

Usage:  python tools/check_numbers.py [--verbose]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = "fr-original"
RESULTS = ROOT / "reports" / "nn" / "results"

# (label, French original paths at the tag, current English paths)
GROUPS = [
    ("README", ["README.md"], ["README.md"]),
    ("diary + appendix", ["reports/nn/diary.md"],
     ["reports/nn/diary.md", "reports/nn/diary_appendix.md"]),
    ("oral notes", ["reports/nn/oral_notes.md"], ["reports/nn/oral_notes.md"]),
    ("errata", ["reports/errata.md"], ["reports/errata.md"]),
    ("pre-registration", ["reports/nn/preregistration.md"], ["reports/nn/preregistration.md"]),
    ("experiments report (generated)", ["reports/nn/experiments_results.md"],
     ["reports/nn/experiments_results.md"]),
    ("audit report (generated)", ["reports/nn/audit_results.md"], ["reports/nn/audit_results.md"]),
    ("notebook 05 (sources)", ["notebooks/05_neural_network.ipynb"],
     ["notebooks/05_neural_network.ipynb"]),
]

# Numbers added or removed on purpose by points 1-5 (any file), with the reason.
JUSTIFIED: dict[str, str] = {
    # Point 1: seeds actually used by the audit pilots; what is new in E5/E7.
    "500": "point 1: audit pilot seeds 42-700", "600": "point 1: audit pilot seeds 42-700",
    "700": "point 1: audit pilot seeds 42-700", "800": "point 1: new E7 seeds 800, 900",
    "900": "point 1: new E7 seeds 800, 900", "42": "point 1: seeds 42-400 / 42-700",
    "100": "point 1: seed list", "200": "point 1: seed list", "300": "point 1: seed list",
    "400": "point 1: seed list",
    "4.6": "point 2: old E6 ratio pos_weight=1 (kept visible, revised)",
    "5.5": "point 2: old E6 ratio v2 (kept visible, revised)",
    # Point 2: equal-epoch horizons.
    "17": "point 2: H = shortest training (17 epochs)", "10": "point 2: H = 10",
    "15": "point 2: H = 15",
    "16": "point 2: E6 arm hidden_layers=[16]", "64": "point 2: E6 arms [64], [128, 64]",
    "128": "point 2: E6 arm hidden_layers=[128, 64]",
    "0.0003": "point 2: E6 arm lr 3e-4 (written 0.0003)","1": "point 2/3: 'epochs 1..H' / list numbering",
    # Point 3: E5 claims bootstrap set-up and E5 numbers repeated next to the CI.
    "2000": "point 3: B = 2000", "2026": "point 3: bootstrap seed 2026 / dates",
    "95": "point 3: 95 % CI", "4": "point 3: 4 folds / 4 arms", "5": "point 3: 5 ensembles",
    "7.5": "point 3: '7.5 SE' completed by the CI", "0.019": "point 3: E5 pos_weight=1 gap",
    "0.0187": "point 3: E5 pos_weight=1 gap", "0.0146": "point 3: reco_journal gap",
    "0.0172": "point 3: both ingredients gap", "0.0010": "point 3: warm-up gap",
    "0.015": "point 3: reco_journal gap (3 decimals)", "0.017": "point 3: both gap (3 dec.)",
    "0.001": "point 3: warm-up gap (3 dec.)",
    # Point 5: the concise diary links to the appendix; section numbering.
    "2": "list numbering / 2 SE rule", "3": "list numbering", "6": "list numbering",
    "8": "embedding dim <= 8 / x8 rise", "0": "zero / CI bound",
    # Point 6: the English README's "Language" section and the translation note.
    "2.5": "README: word-count target", "12": "dates (2026-12-10)",
}


def git_show(path: str) -> str:
    out = subprocess.run(["git", "show", f"{TAG}:{path}"], cwd=ROOT, capture_output=True,
                         text=True)
    return out.stdout if out.returncode == 0 else ""


def notebook_text(raw: str) -> str:
    if not raw:
        return ""
    nb = json.loads(raw)
    return "\n".join("".join(c["source"]) for c in nb["cells"])


def norm(token: str) -> str:
    """Canonical form: no trailing zeros issue (0.10 and 0.1 stay distinct on purpose:
    a change of rounding is a change of number), no leading '+'."""
    return str(Decimal(token)) if "." in token else str(int(token))


def strip_code_blocks(text: str) -> str:
    """Fenced code blocks (shell commands, JSON payloads) are not translated and
    hold English-formatted data such as ``"more than 69,000"``: left out."""
    return re.sub(r"```.*?```", "", text, flags=re.S)


def numbers_fr(text: str) -> set[str]:
    text = strip_code_blocks(text)
    text = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", text)   # 11 337 -> 11337
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)                          # 0,1537 -> 0.1537
    return {norm(t) for t in re.findall(r"\d+(?:\.\d+)?", text)}


def numbers_en(text: str) -> set[str]:
    text = strip_code_blocks(text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)                  # 11,337 -> 11337
    return {norm(t) for t in re.findall(r"\d+(?:\.\d+)?", text)}


def auto_justified() -> dict[str, str]:
    """Numbers of the new CSVs of the second audit, at 1 to 4 decimals."""
    out: dict[str, str] = {}
    sources = []
    if (RESULTS / "bootstrap_E5.csv").exists():
        b = pd.read_csv(RESULTS / "bootstrap_E5.csv")
        sources.append(("point 3: bootstrap_E5.csv",
                        b[["delta", "ci_seeds_low", "ci_seeds_high", "ci_seeds_claims_low",
                           "ci_seeds_claims_high"]].to_numpy().ravel()))
    if (RESULTS / "E6_summary.csv").exists():
        e6 = pd.read_csv(RESULTS / "E6_summary.csv")
        cols = [c for c in e6.columns if c.startswith("val_loss_rise_at") or c == "n_epochs_median"]
        sources.append(("point 2: E6_summary.csv, equal-epoch columns", e6[cols].to_numpy().ravel()))
    if (RESULTS / "bootstrap_D.csv").exists():
        d = pd.read_csv(RESULTS / "bootstrap_D.csv")
        sources.append(("point 4: bootstrap_D.csv, seeds + claims CI next to the effect rows",
                        d[["delta", "ci_seeds_low", "ci_seeds_high", "ci_seeds_claims_low",
                           "ci_seeds_claims_high"]].to_numpy().ravel()))
    if (RESULTS / "E7_selection.csv").exists():
        e7 = pd.read_csv(RESULTS / "E7_selection.csv")
        sources.append(("point 1/5: E7_selection.csv, MLP CV PR-AUC per seed",
                        e7[["mlp_cv_pr_auc"]].to_numpy().ravel()))
    for reason, values in sources:
        for v in values:
            for d in range(0, 5):
                out.setdefault(norm(f"{abs(float(v)):.{d}f}"), reason)
    return out


def main() -> int:
    verbose = "--verbose" in sys.argv
    allowed = {**auto_justified(), **JUSTIFIED}
    unjustified = 0
    for label, old_paths, new_paths in GROUPS:
        old_txt = "\n".join(notebook_text(git_show(p)) if p.endswith(".ipynb") else git_show(p)
                            for p in old_paths)
        new_txt = "\n".join(
            notebook_text((ROOT / p).read_text(encoding="utf-8")) if p.endswith(".ipynb")
            else (ROOT / p).read_text(encoding="utf-8")
            for p in new_paths if (ROOT / p).exists())
        if not old_txt:
            print(f"[{label}] no French original at {TAG}: skipped")
            continue
        old, new = numbers_fr(old_txt), numbers_en(new_txt)
        removed, added = sorted(old - new, key=float), sorted(new - old, key=float)
        bad = [("removed", n) for n in removed if n not in allowed] + \
              [("added", n) for n in added if n not in allowed]
        unjustified += len(bad)
        status = "OK" if not bad else "FAIL"
        print(f"[{label}] {status}: {len(old)} numbers in the original, {len(new)} now; "
              f"{len(removed)} removed, {len(added)} added, {len(bad)} unjustified")
        for kind, n in bad:
            print(f"    UNJUSTIFIED {kind}: {n}")
        if verbose:
            for kind, lst in (("removed", removed), ("added", added)):
                for n in lst:
                    if n in allowed:
                        print(f"    {kind} {n}: {allowed[n]}")
    print("check_numbers:", "OK" if unjustified == 0 else f"{unjustified} unjustified difference(s)")
    return 0 if unjustified == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
