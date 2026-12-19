#!/usr/bin/env python3
"""Paired comparison of quantized arms against a reference, on the same token positions.

Reads the per-position dumps written by ``muse_glimmer_study.py eval`` and ``muse_glimmer_int4.py eval``
(``<arm>.pt`` with ``kl``, ``agree``, ``margin``, ``nll_s``, ``nll_t``). For every arm and class of positions it reports
the arm's value and its difference from the reference on the same positions, with a 95% interval from a bootstrap over
blocks of consecutive positions (neighbouring positions are not independent).

Metrics:
  top1_agreement_pct   agreement of the arm's most likely token with the teacher's (percent)
  top1_decisive_pct    the same on positions where the teacher's top choice leads by at least one nat
  kl                   KL(teacher || arm)
  delta_nll            NLL of the arm minus NLL of the teacher on the real next token, in nats; 100 x delta_nll is about
                       the relative change in perplexity, in percent (positive = worse than the teacher)

Classes: ``assistant`` and ``text`` (from ``eval_classes.pt``: 1 = assistant response, 2 = raw text) and one class per
source label in the labels file (positions of class 1 or 2 in rows with that label).

``--ref teacher`` compares against the teacher itself: the delta is then the value, with its interval.

``--keep`` restricts scoring to a subset of positions, e.g. those that share no long token window with the calibration
data used for tuning (see ``muse_glimmer_quant.py prep``'s overlap check).

Usage:
  muse_glimmer_paired.py --evals DIR --run DIR --labels FILE --ref ARM [--arms A B ...] [--keep MASK.pt] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import os

import torch

METRICS = ("top1_agreement_pct", "top1_decisive_pct", "kl", "delta_nll")


def load(evals: str, name: str, rows: int, length: int) -> dict[str, torch.Tensor]:
    m = torch.load(os.path.join(evals, name + ".pt"))
    nll = torch.zeros((rows, length), dtype=torch.double)
    nll[:, : length - 1] = (m["nll_s"].double() - m["nll_t"].double()).view(rows, length - 1)
    return {"kl": m["kl"].double().clamp_min(0).view(rows, length), "agree": m["agree"].double().view(rows, length),
            "nll": nll, "decisive": m["margin"].view(rows, length) >= 1.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", required=True, help="folder with the <arm>.pt dumps")
    ap.add_argument("--run", required=True, help="folder with eval_classes.pt of the same evaluation set")
    ap.add_argument("--labels", required=True, help="JSON list with one source label per evaluation row")
    ap.add_argument("--ref", required=True, help="reference arm, or `teacher`")
    ap.add_argument("--arms", nargs="*", default=None, help="default: every dump in --evals")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--keep", default=None,
                    help="optional boolean tensor (.pt) of the evaluation shape: only positions marked True are scored")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    classes = torch.load(os.path.join(a.run, "eval_classes.pt"))
    rows, length = classes.shape
    labels = json.load(open(a.labels))
    keep = torch.load(a.keep).bool() if a.keep else torch.ones((rows, length), dtype=torch.bool)
    masks = {"assistant": (classes == 1) & keep, "text": (classes == 2) & keep}
    for label in sorted(set(labels)):
        sel = torch.zeros((rows, length), dtype=torch.bool)
        sel[[i for i, v in enumerate(labels) if v == label]] = True
        masks[label] = sel & (classes > 0) & keep

    gen = torch.Generator().manual_seed(0)

    def interval(values: torch.Tensor) -> tuple[float, float, float]:
        n = values.numel()
        blocks = max(1, n // a.block)
        means = values[: blocks * a.block].view(blocks, a.block).mean(1)
        draws = means[torch.randint(0, blocks, (a.resamples, blocks), generator=gen)].mean(1)
        lo, hi = draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
        shift = float(values.mean()) - float(means.mean())
        return float(values.mean()), lo + shift, hi + shift

    if a.ref == "teacher":
        zero = torch.zeros((rows, length), dtype=torch.double)
        ref = {"kl": zero, "agree": zero + 1, "nll": zero, "decisive": None}
    else:
        ref = load(a.evals, a.ref, rows, length)
    arms = a.arms or sorted(f[:-3] for f in os.listdir(a.evals) if f.endswith(".pt"))
    out: dict = {"reference": a.ref, "keep": os.path.basename(a.keep) if a.keep else None,
                 "positions": {c: int(m.sum()) for c, m in masks.items()}, "arms": {}}
    for arm in arms:
        m = load(a.evals, arm, rows, length)
        res = {}
        for c, mask in masks.items():
            last = mask.clone()
            last[:, length - 1] = False  # no real next token after the last position
            dec = mask & m["decisive"]
            r = {}
            for metric, key, sel, scale in (("top1_agreement_pct", "agree", mask, 100.0), ("top1_decisive_pct", "agree", dec, 100.0),
                                            ("kl", "kl", mask, 1.0), ("delta_nll", "nll", last, 1.0)):
                value = float(m[key][sel].mean()) * scale
                delta, lo, hi = interval(((m[key] - ref[key]) * scale)[sel])
                r[metric] = {"value": value, "delta": delta, "lo": lo, "hi": hi}
            res[c] = r
        out["arms"][arm] = res
        t = res["text"] if "text" in res else next(iter(res.values()))
        print(f"{arm:24s} text: top-1 {t['top1_agreement_pct']['value']:6.2f} ({t['top1_agreement_pct']['delta']:+.2f}) "
              f"delta_nll {t['delta_nll']['value']:+.4f} ({t['delta_nll']['delta']:+.4f} "
              f"[{t['delta_nll']['lo']:+.4f}, {t['delta_nll']['hi']:+.4f}])")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
