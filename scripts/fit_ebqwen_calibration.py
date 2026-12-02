"""Fit and externally validate a probability calibration for EBQwen jersey answers.

Fit data: E-BARD torso crops with numeric labels, CV split by sequence. External
check: synthetic renders (numeric styles) and unlabelled negatives from both sets
(E-BARD NaN / synthetic wordmark, blank, ...) to measure false-positive admission.

Isotonic regression saturates at 1.0 with ~350 rows per length, so the comparison
includes Platt scaling on logit(score) (smooth, extrapolates mildly) and a
binned PAVA with Laplace smoothing and a minimum block size.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

_EPS = 1e-4


def logit(score):
    clipped = np.clip(np.asarray(score, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(clipped / (1 - clipped))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def fit_platt(x: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """Newton-Raphson fit of sigmoid(a * x + b) with an L2 penalty on the slope."""
    design = np.column_stack([x, np.ones_like(x)])
    weights = np.array([l2, 0.0])
    beta = np.zeros(2)
    for _ in range(100):
        p = sigmoid(design @ beta)
        grad = design.T @ (p - y) + weights * beta
        curvature = (design * (p * (1 - p))[:, None]).T @ design + np.diag(weights + 1e-9)
        step = np.linalg.solve(curvature, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def fit_binned_pava(
    x: np.ndarray, y: np.ndarray, bins: int = 16, min_block: int = 20, alpha: float = 1.0
):
    """Quantile-binned isotonic curve with Laplace smoothing; returns knots (xs, ys)."""
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = x[0], x[-1] + 1e-9
    centers, rates, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (x >= lo) & (x < hi)
        if mask.sum() == 0:
            continue
        centers.append(float(x[mask].mean()))
        counts.append(int(mask.sum()))
        rates.append(float((y[mask].sum() + alpha) / (mask.sum() + 2 * alpha)))
    centers, rates, counts = np.array(centers), np.array(rates), np.array(counts, dtype=float)
    values, weights, starts = rates.copy(), counts.copy(), np.arange(len(rates))
    i = 0
    while i < len(values) - 1:
        if values[i] > values[i + 1] or (weights[i] < min_block and i + 1 < len(values)):
            total = weights[i] + weights[i + 1]
            values[i] = (values[i] * weights[i] + values[i + 1] * weights[i + 1]) / total
            weights[i] = total
            starts[i + 1] = starts[i]
            values = np.delete(values, i + 1)
            weights = np.delete(weights, i + 1)
            starts = np.delete(starts, i + 1)
            i = max(i - 1, 0)
        else:
            i += 1
    return centers[starts], values


def apply_knots(score, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    flat = np.atleast_1d(np.asarray(score, dtype=np.float64))
    idx = np.clip(np.searchsorted(xs, flat, side="right") - 1, 0, len(xs) - 1)
    out = np.where(flat < xs[0], ys[0], ys[idx])
    return np.where(flat > xs[-1], ys[-1], out)


def auc(scores: np.ndarray, correct: np.ndarray) -> float:
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    pos = correct.sum()
    neg = len(correct) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[correct].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if mask.any():
            total += mask.mean() * abs(probs[mask].mean() - correct[mask].mean())
    return float(total)


def brier(probs: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((probs - correct) ** 2))


def build_model(kind: str, rows: list[dict]):
    """Returns (callable row -> P(correct), JSON spec)."""
    if kind == "platt_per_length":
        params = {}
        for digits in (1, 2):
            part = [r for r in rows if r["digits"] == digits]
            params[digits] = fit_platt(
                logit([r["score"] for r in part]),
                np.array([r["correct"] for r in part], dtype=float),
            )

        def model(row):
            if not row["digits"]:
                return 0.0
            a, b = params[row["digits"]]
            return float(sigmoid(a * logit(row["score"]) + b))

        return model, {"kind": kind, "params": {str(k): list(v) for k, v in params.items()}}
    if kind == "platt_global":
        params = fit_platt(
            logit([r["score"] for r in rows]),
            np.array([r["correct"] for r in rows], dtype=float),
        )

        def model(row):
            if not row["digits"]:
                return 0.0
            return float(sigmoid(params[0] * logit(row["score"]) + params[1]))

        return model, {"kind": kind, "params": list(params)}
    if kind == "pava_per_length":
        curves = {}
        for digits in (1, 2):
            part = [r for r in rows if r["digits"] == digits]
            curves[digits] = fit_binned_pava(
                np.array([r["score"] for r in part]),
                np.array([r["correct"] for r in part], dtype=float),
            )

        def model(row):
            if not row["digits"]:
                return 0.0
            xs, ys = curves[row["digits"]]
            return float(apply_knots(row["score"], xs, ys)[0])

        return model, {
            "kind": kind,
            "curves": {
                str(k): {"x": xs.tolist(), "p": ys.tolist()} for k, (xs, ys) in curves.items()
            },
        }
    if kind == "pava_global":
        xs, ys = fit_binned_pava(
            np.array([r["score"] for r in rows]),
            np.array([r["correct"] for r in rows], dtype=float),
        )

        def model(row):
            if not row["digits"]:
                return 0.0
            return float(apply_knots(row["score"], xs, ys)[0])

        return model, {"kind": kind, "curves": {"0": {"x": xs.tolist(), "p": ys.tolist()}}}
    raise ValueError(kind)


KINDS = ("platt_per_length", "platt_global", "pava_per_length", "pava_global")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roi-mode", default="native")
    parser.add_argument("--variant", choices=("auto", *KINDS), default="auto")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.raw.read_text().splitlines()
        if line.strip() and json.loads(line).get("roi_mode") == args.roi_mode
    ]
    labelled, negatives = [], []
    for row in rows:
        if row.get("status") != "ok":
            continue
        text = (row.get("text") or "").strip()
        digits = len(text) if text.isdigit() and 1 <= len(text) <= 2 else 0
        item = {
            "dataset": row["dataset"],
            "seq": Path(row["id"]).parent.name,
            "score": float(row["score"]),
            "text": text,
            "digits": digits,
            "correct": None,
        }
        truth = (row.get("truth") or "").strip()
        has_truth = row.get("has_truth", truth.isdigit())
        if has_truth and truth.isdigit() and len(truth) <= 2:
            item["correct"] = int(text) == int(truth) if digits else False
            labelled.append(item)
        else:
            negatives.append(item)

    fit_set = [r for r in labelled if r["dataset"] == "validation-subset"]
    ext_set = [r for r in labelled if r["dataset"] != "validation-subset"]
    neg_fit = [r for r in negatives if r["dataset"] == "validation-subset"]
    neg_ext = [r for r in negatives if r["dataset"] != "validation-subset"]
    print(
        f"roi={args.roi_mode} labelled={len(labelled)} (fit {len(fit_set)}, ext {len(ext_set)}) "
        f"negatives={len(negatives)} (fit {len(neg_fit)}, ext {len(neg_ext)})"
    )
    print(
        f"fit accuracy={np.mean([r['correct'] for r in fit_set]):.4f} "
        f"ext accuracy={np.mean([r['correct'] for r in ext_set]):.4f}"
    )

    seqs = sorted({r["seq"] for r in fit_set})
    rng = np.random.default_rng(7)
    rng.shuffle(seqs)
    folds = [set(seqs[i :: args.folds]) for i in range(args.folds)]
    cv = {}
    for kind in KINDS:
        probs, correct_all = [], []
        for held in folds:
            train = [r for r in fit_set if r["seq"] not in held]
            test = [r for r in fit_set if r["seq"] in held]
            model, _ = build_model(kind, train)
            probs.extend(model(r) for r in test)
            correct_all.extend(r["correct"] for r in test)
        probs = np.array(probs)
        correct = np.array(correct_all, dtype=bool)
        cv[kind] = (brier(probs, correct), ece(probs, correct))
        print(f"{kind:18s} cv Brier={cv[kind][0]:.4f} ECE={cv[kind][1]:.4f}")

    kind = args.variant if args.variant != "auto" else min(KINDS, key=lambda k: cv[k][0])
    print(f"\nselected: {kind}")

    model, spec = build_model(kind, fit_set)
    fit_probs = np.array([model(r) for r in fit_set])
    ext_probs = np.array([model(r) for r in ext_set])
    fit_correct = np.array([r["correct"] for r in fit_set], dtype=bool)
    ext_correct = np.array([r["correct"] for r in ext_set], dtype=bool)
    for label, probs, correct in (
        ("fit", fit_probs, fit_correct),
        ("ext", ext_probs, ext_correct),
    ):
        print(f"{label}: Brier={brier(probs, correct):.4f} ECE={ece(probs, correct):.4f}")

    print("\nframe gate sweep")
    neg_probs = np.array([model(r) for r in neg_fit])
    neg_numeric = np.array([r["digits"] > 0 for r in neg_fit])
    ext_neg_probs = np.array([model(r) for r in neg_ext])
    ext_neg_numeric = np.array([r["digits"] > 0 for r in neg_ext])
    sweeps = {}
    for tau in (0.80, 0.85, 0.90, 0.92, 0.95):
        admit = fit_probs >= tau
        ext_admit = ext_probs >= tau
        sweeps[str(tau)] = {
            "fit_coverage": round(float(admit.mean()), 4),
            "fit_precision": round(float(fit_correct[admit].mean()) if admit.any() else 0.0, 4),
            "fit_neg_admission": round(float(((neg_probs >= tau) & neg_numeric).mean()), 4)
            if len(neg_fit)
            else None,
            "ext_coverage": round(float(ext_admit.mean()), 4),
            "ext_precision": round(
                float(ext_correct[ext_admit].mean()) if ext_admit.any() else 0.0, 4
            ),
            "ext_neg_admission": round(float(((ext_neg_probs >= tau) & ext_neg_numeric).mean()), 4)
            if len(neg_ext)
            else None,
        }
        print(f"  tau={tau:.2f} {sweeps[str(tau)]}")

    print("\ntrack gate sweep on E-BARD sequences")
    by_seq = defaultdict(list)
    for row in fit_set:
        by_seq[row["seq"]].append(row)
    truth_by_seq = defaultdict(set)
    for row in rows:
        if (
            row.get("status") == "ok"
            and (row.get("truth") or "").isdigit()
            and row.get("dataset") == "validation-subset"
        ):
            truth_by_seq[Path(row["id"]).parent.name].add(row["truth"])
    single = [s for s, v in truth_by_seq.items() if len(v) == 1]
    print(f"  sequences={len(by_seq)} single-truth={len(single)}")

    def track_confirm(seq_rows, accept, tau_track):
        votes, supports = {}, {}
        for r in seq_rows:
            p = accept(r)
            if p is None:
                continue
            number = int(r["text"])
            votes[number] = votes.get(number, 0.0) + p
            supports[number] = supports.get(number, 0) + 1
        if not votes:
            return None
        ranked = sorted(votes, key=lambda n: (-votes[n], n))
        best_n = ranked[0]
        mean_p = votes[best_n] / supports[best_n]
        runner = votes[ranked[1]] / supports[ranked[1]] if len(ranked) > 1 else 0.0
        if supports[best_n] >= 3 and mean_p >= tau_track and mean_p - runner >= 0.15:
            return best_n
        return None

    track_sweeps = []
    for tau_frame in (0.85, 0.90, 0.92):
        for tau_track in (0.88, 0.90, 0.92, 0.95):
            confirmed = hit = 0
            for seq in single:
                truth = int(next(iter(truth_by_seq[seq])))

                def accept(r, tau=tau_frame):
                    if not r["digits"]:
                        return None
                    p = model(r)
                    return p if p >= tau else None

                best_n = track_confirm(by_seq.get(seq, []), accept, tau_track)
                if best_n is not None:
                    confirmed += 1
                    hit += best_n == truth
            track_sweeps.append(
                {
                    "tau_frame": tau_frame,
                    "tau_track": tau_track,
                    "coverage": round(confirmed / max(len(single), 1), 4),
                    "precision": round(hit / confirmed, 4) if confirmed else 0.0,
                    "confirmed": confirmed,
                }
            )
    for item in track_sweeps:
        print(f"  {item}")

    raw_confirmed = raw_hit = 0
    for seq in single:
        truth = int(next(iter(truth_by_seq[seq])))

        def accept_raw(r):
            if not r["digits"] or r["score"] < 0.85:
                return None
            return r["score"]

        best_n = track_confirm(by_seq.get(seq, []), accept_raw, 0.90)
        if best_n is not None:
            raw_confirmed += 1
            raw_hit += best_n == truth
    raw_baseline = {
        "tau_frame": 0.85,
        "tau_track": 0.90,
        "coverage": round(raw_confirmed / max(len(single), 1), 4),
        "precision": round(raw_hit / raw_confirmed, 4) if raw_confirmed else 0.0,
        "confirmed": raw_confirmed,
    }
    print(f"  raw baseline {raw_baseline}")

    payload = {
        "model_id": "GabrieleGiudici/EBQwen2.5-VL-3B",
        "revision": "c6a93cbb325f9d20236f85bcaba7827a2808443e",
        "roi_mode": args.roi_mode,
        "calibration": spec,
        "cv": {k: {"brier": v[0], "ece": v[1]} for k, v in cv.items()},
        "frame_gate_sweep": sweeps,
        "track_gate_sweep": track_sweeps,
        "raw_track_baseline": raw_baseline,
        "counts": {
            "fit_labelled": len(fit_set),
            "fit_negatives": len(neg_fit),
            "ext_labelled": len(ext_set),
            "ext_negatives": len(neg_ext),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
