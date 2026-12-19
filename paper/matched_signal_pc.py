"""Signal-matched PC control for the time-ordered pure-order experiment.

For each original k=3 coupling draw, an independent k=2 direction is rescaled
until its exact I(X_1,...,X_4;Y) equals that of the k=3 law. The two data sets
use the same source/target random stream. This controls total target signal,
not the parent-wise margins; those are reported separately.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baselines_cda import generate_cross_sectional, run_pc  # noqa: E402

N_SOURCES = 4
STATES = np.asarray(list(itertools.product((-1.0, 1.0), repeat=N_SOURCES)))


def exact_joint(k: int, coupling: np.ndarray) -> np.ndarray:
    field = np.zeros(len(STATES))
    for coeff, group in zip(coupling, itertools.combinations(range(N_SOURCES), k - 1)):
        field += coeff * np.prod(STATES[:, group], axis=1)
    p_plus = 1.0 / (1.0 + np.exp(-2.0 * field))
    return np.column_stack((1.0 - p_plus, p_plus)).reshape((2,) * 5) / 16.0


def entropy(joint: np.ndarray, keep: tuple[int, ...]) -> float:
    drop = tuple(i for i in range(5) if i not in keep)
    marginal = joint.sum(axis=drop) if drop else joint
    positive = marginal[marginal > 0]
    return float(-np.sum(positive * np.log2(positive)))


def exact_information(joint: np.ndarray) -> dict[str, float]:
    x = (0, 1, 2, 3)
    y = (4,)
    full = (0, 1, 2, 3, 4)
    total = entropy(joint, x) + entropy(joint, y) - entropy(joint, full)
    marginal = []
    full_parent = []
    for i in range(N_SOURCES):
        z = tuple(j for j in range(N_SOURCES) if j != i)
        marginal.append(entropy(joint, (i,)) + entropy(joint, y) - entropy(joint, (i, 4)))
        full_parent.append(
            entropy(joint, (i,) + z) + entropy(joint, y + z)
            - entropy(joint, (i, 4) + z) - entropy(joint, z)
        )
    return {
        "total_mi": total,
        "mean_marginal_mi": float(np.mean(marginal)),
        "min_full_parent_cmi": float(np.min(full_parent)),
    }


def match_pairwise_total_mi(target_mi: float, direction: np.ndarray) -> np.ndarray:
    low, high = 0.0, 1.0
    while exact_information(exact_joint(2, high * direction))["total_mi"] < target_mi:
        high *= 2.0
        if high > 64.0:
            raise ValueError("Could not bracket the total-information match")
    for _ in range(45):
        middle = (low + high) / 2.0
        if exact_information(exact_joint(2, middle * direction))["total_mi"] < target_mi:
            low = middle
        else:
            high = middle
    return ((low + high) / 2.0) * direction


def bootstrap_interval(values: np.ndarray, seed: int, resamples: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    return tuple(float(q) for q in np.quantile(values[indices].mean(axis=1), (0.025, 0.975)))


def run(n_trials: int, n_samples: int, seed_base: int, alpha_values: tuple[float, ...]) -> list[dict]:
    rows = []
    for trial in range(n_trials):
        coupling_rng = np.random.default_rng(np.random.SeedSequence([seed_base, 3, trial, 0]))
        j3 = coupling_rng.uniform(-1, 1, 6) * 0.2
        direction_rng = np.random.default_rng(np.random.SeedSequence([seed_base, 3, trial, 5]))
        pairwise_direction = direction_rng.uniform(-1, 1, N_SOURCES)
        exact3 = exact_information(exact_joint(3, j3))
        j2 = match_pairwise_total_mi(exact3["total_mi"], pairwise_direction)
        exact2 = exact_information(exact_joint(2, j2))
        if abs(exact2["total_mi"] - exact3["total_mi"]) > 1e-10:
            raise AssertionError("Total-information match failed")
        sample_seed = int(np.random.SeedSequence(
            [seed_base, 3, n_samples, trial, 1]
        ).generate_state(1)[0])
        data3 = generate_cross_sectional(N_SOURCES, 3, j3, n_samples, seed=sample_seed)
        data2 = generate_cross_sectional(N_SOURCES, 2, j2, n_samples, seed=sample_seed)
        for alpha in alpha_values:
            recall3 = len(run_pc(data3, N_SOURCES, alpha)) / N_SOURCES
            recall2 = len(run_pc(data2, N_SOURCES, alpha)) / N_SOURCES
            rows.append({
                "trial": trial,
                "N": n_samples,
                "alpha": alpha,
                "k3_total_mi": exact3["total_mi"],
                "k2_total_mi": exact2["total_mi"],
                "k3_mean_marginal_mi": exact3["mean_marginal_mi"],
                "k2_mean_marginal_mi": exact2["mean_marginal_mi"],
                "k3_min_full_parent_cmi": exact3["min_full_parent_cmi"],
                "k2_min_full_parent_cmi": exact2["min_full_parent_cmi"],
                "k3_pc_recall": recall3,
                "k2_pc_recall": recall2,
                "paired_recall_difference": recall2 - recall3,
            })
        if (trial + 1) % 20 == 0:
            print(f"completed {trial + 1}/{n_trials} matched trials", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--N", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "matched_rerun.csv")
    args = parser.parse_args()
    rows = run(args.trials, args.N, args.seed, (0.05, 0.01))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"design": {
        "trials": args.trials, "N": args.N, "seed": args.seed,
        "alpha_values": [0.05, 0.01], "match": "exact total I(X;Y) per trial",
        "bootstrap_resamples": args.bootstrap,
    }, "by_alpha": {}}
    for alpha in (0.05, 0.01):
        subset = [row for row in rows if row["alpha"] == alpha]
        summary["by_alpha"][str(alpha)] = {}
        for key in ("k3_total_mi", "k2_total_mi", "k3_mean_marginal_mi",
                    "k2_mean_marginal_mi", "k3_min_full_parent_cmi",
                    "k2_min_full_parent_cmi", "k3_pc_recall", "k2_pc_recall",
                    "paired_recall_difference"):
            values = np.asarray([row[key] for row in subset])
            summary["by_alpha"][str(alpha)][key] = {
                "mean": float(values.mean()),
                "ci95": bootstrap_interval(values, args.seed + int(100 * alpha), args.bootstrap),
            }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
