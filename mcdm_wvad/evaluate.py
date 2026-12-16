"""Compute the paper's frame-level scoring and adapter comparisons."""
import argparse
import csv

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from .common import read, require, sha
from .core_v53 import load_arrays


def frame_metrics(segment_scores, frame_labels, frames_per_segment):
    scores = np.repeat(segment_scores, frames_per_segment)
    require(scores.ndim == frame_labels.ndim == 1 and len(scores) == len(frame_labels),
            "Segment scores and frame labels do not align")
    require(np.isfinite(scores).all() and np.array_equal(np.unique(frame_labels), [0, 1]),
            "Expected finite scores and binary labels with both classes")
    precision, recall, _ = precision_recall_curve(frame_labels, scores)
    return {
        "ROC_AUC_pct": 100 * roc_auc_score(frame_labels, scores),
        "AP_pct": 100 * average_precision_score(frame_labels, scores),
        "PR_trapezoid_pct": 100 * auc(recall, precision),
    }


def evaluate(config, scores, labels, alpha):
    original = scores["multiprototype"]
    full = scores["memory_multiprototype"]
    rows = {
        "reference": scores["B1"],
        "original_multicenter": original,
        "refined_multicenter": full,
        "full_dual_memory": (1.0 - alpha) * original + alpha * full,
    }
    for method, historical_key in config["control_scores"].items():
        refined_key = method + "_refined"
        if refined_key in scores:
            refined = scores[refined_key]
        elif historical_key in scores:
            # Archived controls store the mean of the original and refined paths.
            refined = 2.0 * scores[historical_key] - original
        else:
            continue
        rows[method] = (1.0 - alpha) * original + alpha * refined
    return [
        {"dataset": config["dataset"], "configuration": name, "refined_weight": alpha,
         **frame_metrics(values, labels, config["frames_per_segment"])}
        for name, values in rows.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scores", required=True, help="JSON array manifest or NPZ file")
    parser.add_argument("--labels", required=True, help="Binary frame-label NPY in dataset test order")
    parser.add_argument("--output", required=True, help="CSV destination")
    parser.add_argument("--alpha", type=float, nargs="+", help="One or more refined-path weights")
    parser.add_argument("--verify-paper-inputs", action="store_true", help="Check the archived frame-label hash")
    args = parser.parse_args()
    config = read(args.config)
    if args.verify_paper_inputs:
        require(sha(args.labels) == config["frame_labels_sha256"], "Frame labels differ from the paper archive")
    scores = load_arrays(args.scores) if args.scores.lower().endswith(".json") else np.load(args.scores, allow_pickle=False)
    labels = np.load(args.labels, allow_pickle=False)
    if args.verify_paper_inputs:
        require(len(labels) == config["test_frames"], "Unexpected test frame count")
    weights = args.alpha if args.alpha is not None else [config["alpha"]]
    require(all(0 <= alpha <= 1 for alpha in weights), "Fusion weights must be between zero and one")
    with scores:
        rows = [row for alpha in weights for row in evaluate(config, scores, labels, alpha)]
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
