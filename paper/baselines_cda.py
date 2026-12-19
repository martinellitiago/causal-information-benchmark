"""
Baseline CDA experiment on the time-ordered pure-order causal DGP.

DGP for PC / GES: i.i.d. rows (X(t-1), Y(t)) from the conditional mechanism.
DGP for PCMCI: time-lagged model X(t) i.i.d. Rademacher, Y(t)|X(t-1) from
     the same conditional mechanism, so lag-1 structure exists for PCMCI.

For k odd (k=3,5): I(X_i;Y)=0 identically -> synergistic parents missed.
For k=2: I(X_i;Y)>0 -> pairwise control (should be recovered).

All reported baselines are matched to binary data: PC and PCMCI use the
likelihood-ratio G-squared test, and GES uses the discrete BDeu local score.
"""

import numpy as np
from itertools import combinations
import warnings
import argparse
import csv
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
from tqdm import tqdm

# ── True parent set ──────────────────────────────────────────────────────────

def true_parents(n):
    """All sources X_0,...,X_{n-1} are true parents of Y=X_n."""
    return set(range(n))

# ── Time-lagged DGP for PCMCI ────────────────────────────────────────────────

def generate_lagged_ts(n, k, J_coeffs, T, beta=1.0, seed=0):
    """
    Time-lagged DGP: X_i(t) i.i.d. Rademacher ±1; Y(t) | X(t-1) from
    the conditional mechanism:
        P(Y=+1 | X=x) = sigmoid(2β * field(x))
        field(x) = Σ_{|α|=k-1} J_α ∏_{i∈α} x_i
    Returns (T, n+1) array: cols 0..n-1 are X(t), col n is Y(t).
    PCMCI at lag 1 will look for X_j(t-1) → Y(t), which is the true structure.
    """
    rng = np.random.default_rng(seed)
    alpha_sets = list(combinations(range(n), k - 1))
    data = np.zeros((T, n + 1))
    x_prev = rng.choice([-1, 1], size=n).astype(float)

    for t in range(T):
        x_curr = rng.choice([-1, 1], size=n).astype(float)
        field = sum(
            J_coeffs[j] * float(np.prod(x_prev[list(alpha)]))
            for j, alpha in enumerate(alpha_sets)
        )
        prob_y1 = 1.0 / (1.0 + np.exp(-2.0 * beta * field))
        y = 1.0 if rng.random() < prob_y1 else -1.0
        data[t, :n] = x_curr
        data[t, n] = y
        x_prev = x_curr

    return data


def generate_cross_sectional(n, k, J_coeffs, n_samples, beta=1.0, seed=0):
    """Generate i.i.d. samples from the time-ordered causal kernel.

    Sources are mutually exogenous Rademacher variables and the target is drawn
    from the same conditional Gibbs mechanism used by ``generate_lagged_ts``:

        P(Y=+1 | X=x) = sigmoid(2 beta * field(x)).

    Each row represents (X(t-1), Y(t)); dropping the time labels gives the
    cross-sectional input expected by PC and GES without replacing the causal
    source distribution by the equilibrium marginal of a joint Gibbs model.
    """
    rng = np.random.default_rng(seed)
    alpha_sets = list(combinations(range(n), k - 1))
    sources = rng.choice([-1, 1], size=(n_samples, n)).astype(float)
    field = np.zeros(n_samples, dtype=float)
    for j, alpha in enumerate(alpha_sets):
        field += J_coeffs[j] * np.prod(sources[:, list(alpha)], axis=1)
    prob_y1 = 1.0 / (1.0 + np.exp(-2.0 * beta * field))
    target = np.where(rng.random(n_samples) < prob_y1, 1.0, -1.0)
    return np.column_stack((sources, target))

# ── PC via causal-learn ──────────────────────────────────────────────────────

def run_pc(data, target_idx, alpha=0.05):
    """
    Run PC algorithm. Returns set of discovered parents of target_idx.
    causal-learn PC returns a GeneralGraph; we read adjacencies.
    """
    from causallearn.search.ConstraintBased.PC import pc
    categorical = ((np.asarray(data) + 1.0) / 2.0).astype(int)
    cg = pc(categorical, alpha=alpha, indep_test="gsq", show_progress=False)
    G = cg.G
    n_vars = data.shape[1]
    parents = set()
    for j in range(n_vars):
        if j == target_idx:
            continue
        # Check if edge j -> target_idx exists (directed) or j -- target_idx (undirected)
        if G.graph[j, target_idx] != 0 or G.graph[target_idx, j] != 0:
            parents.add(j)
    return parents

# ── GES via causal-learn ─────────────────────────────────────────────────────

def run_ges(data, target_idx):
    """Run GES. Returns set of adjacencies of target (directed or undirected)."""
    from causallearn.search.ScoreBased.GES import ges
    categorical = ((np.asarray(data) + 1.0) / 2.0).astype(int)
    record = ges(categorical, score_func="local_score_BDeu")
    G = record["G"]
    n_vars = data.shape[1]
    parents = set()
    for j in range(n_vars):
        if j == target_idx:
            continue
        if G.graph[j, target_idx] != 0 or G.graph[target_idx, j] != 0:
            parents.add(j)
    return parents

# ── PCMCI via tigramite ──────────────────────────────────────────────────────

def run_pcmci(lagged_data, target_idx, alpha=0.05, tau_max=1,
              return_selection=False):
    """
    Run PCMCI on time-lagged data from generate_lagged_ts().
    lagged_data: (T, n_vars) — row t has [X(t), Y(t)] where Y(t)|X(t-1).
    PCMCI at lag 1 tests X_j(t-1) -> Y(t), matching the true lag-1 structure.
    Returns set of lag-1 parents discovered for target_idx.
    """
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.gsquared import Gsquared

    categorical = ((np.asarray(lagged_data) + 1.0) / 2.0).astype(int)
    dataframe = pp.DataFrame(categorical)
    pcmci = PCMCI(dataframe=dataframe,
                  cond_ind_test=Gsquared(n_symbs=2), verbosity=0)
    results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=alpha)
    p_matrix = results["p_matrix"]  # (n_vars, n_vars, tau_max+1)

    parents = set()
    for j in range(lagged_data.shape[1]):
        if j == target_idx:
            continue
        if p_matrix[j, target_idx, 1] < alpha:
            parents.add(j)
    if return_selection:
        selected = {
            j for j, lag in pcmci.all_parents[target_idx]
            if lag == -1 and j != target_idx
        }
        return parents, selected
    return parents

# ── Metrics ──────────────────────────────────────────────────────────────────

def recall(discovered, true):
    if len(true) == 0:
        return float("nan")
    return len(discovered & true) / len(true)

def fnr(discovered, true):
    """False negative rate = missed / total true."""
    if len(true) == 0:
        return float("nan")
    missed = true - discovered
    return len(missed) / len(true)

# ── Main experiment ──────────────────────────────────────────────────────────

def run_experiment(n, k, N, n_trials, J_scale=0.2,
                   alpha_vals=(0.05, 0.01), seed_base=20260818,
                   show_progress=True):
    alpha_sets = list(combinations(range(n), k - 1))
    n_params = len(alpha_sets)
    target_idx = n
    true_pa = true_parents(n)
    results = {
        "ges": [],
        **{
            f"{alg}_{alpha:.2f}": []
            for alpha in alpha_vals
            for alg in ("pc", "pcmci")
        },
    }

    trial_iter = tqdm(
        range(n_trials), desc=f"k={k} N={N}", leave=False,
        disable=not show_progress,
    )
    for trial in trial_iter:
        # Match couplings across N but keep parameter, i.i.d.-sample, and
        # time-series random streams independent.
        coupling_rng = np.random.default_rng(
            np.random.SeedSequence([seed_base, k, trial, 0])
        )
        J = coupling_rng.uniform(-1, 1, n_params) * J_scale
        seed_xs = int(np.random.SeedSequence(
            [seed_base, k, N, trial, 1]
        ).generate_state(1)[0])
        seed_lag = int(np.random.SeedSequence(
            [seed_base, k, N, trial, 2]
        ).generate_state(1)[0])

        data_xs = generate_cross_sectional(
            n, k, J, n_samples=N, seed=seed_xs
        )
        data_lag = generate_lagged_ts(n, k, J, T=N, seed=seed_lag)

        # GES has no alpha parameter and is evaluated only once per trial.
        try:
            disc = run_ges(data_xs, target_idx)
            results["ges"].append(recall(disc, true_pa))
        except Exception as exc:
            warnings.warn(f"GES failed for k={k}, N={N}, trial={trial}: {exc}")
            results["ges"].append(float("nan"))

        for alpha in alpha_vals:
            pc_key = f"pc_{alpha:.2f}"
            pcmci_key = f"pcmci_{alpha:.2f}"
            try:
                disc = run_pc(data_xs, target_idx, alpha=alpha)
                results[pc_key].append(recall(disc, true_pa))
            except Exception as exc:
                warnings.warn(
                    f"PC failed for k={k}, N={N}, alpha={alpha}, "
                    f"trial={trial}: {exc}"
                )
                results[pc_key].append(float("nan"))

            try:
                disc = run_pcmci(data_lag, target_idx, alpha=alpha, tau_max=1)
                results[pcmci_key].append(recall(disc, true_pa))
            except Exception as exc:
                warnings.warn(
                    f"PCMCI failed for k={k}, N={N}, alpha={alpha}, "
                    f"trial={trial}: {exc}"
                )
                results[pcmci_key].append(float("nan"))

    return results


def bootstrap_mean_ci(values, seed, n_boot=5000, confidence=0.95):
    """Trial-level percentile bootstrap interval for mean recall."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return (
        float(values.mean()),
        float(np.quantile(draws, tail)),
        float(np.quantile(draws, 1.0 - tail)),
        int(values.size),
    )


def summarise_condition(raw, k, N, alpha_vals, seed_base, n_boot=5000):
    rows = []
    for alpha in alpha_vals:
        for alg, key in (
            ("PC", f"pc_{alpha:.2f}"),
            ("GES", "ges"),
            ("PCMCI", f"pcmci_{alpha:.2f}"),
        ):
            alpha_code = 0 if alg == "GES" else int(round(alpha * 1000))
            ci_seed = int(np.random.SeedSequence(
                [seed_base, k, N, alpha_code, len(alg)]
            ).generate_state(1)[0])
            mean, low, high, valid = bootstrap_mean_ci(
                raw[key], seed=ci_seed, n_boot=n_boot
            )
            rows.append({
                "k": k,
                "N": N,
                "alpha": alpha,
                "algorithm": alg,
                "mean_recall": mean,
                "ci95_low": low,
                "ci95_high": high,
                "valid_trials": valid,
            })
    return rows


def write_checkpoint(path, metadata, rows):
    payload = {"metadata": metadata, "rows": rows}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path, rows):
    fieldnames = [
        "k", "N", "alpha", "algorithm", "mean_recall",
        "ci95_low", "ci95_high", "valid_trials",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def run_condition(job):
    """One (k, N) cell; seeds depend only on the cell, not on scheduling."""
    k, N, n, n_trials, J_scale, alpha_vals, seed = job
    return run_experiment(
        n=n, k=k, N=N, n_trials=n_trials, J_scale=J_scale,
        alpha_vals=alpha_vals, seed_base=seed, show_progress=False,
    )

# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument(
        "--output", default=str(HERE / "results" / "baselines_rerun.csv")
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    n = 4
    n_trials = 3 if args.quick else args.trials
    N_vals = [500, 1000] if args.quick else [500, 1000, 2000, 5000]
    alpha_vals = (0.05, 0.01)
    J_scale = 0.2

    mode_tag = " [QUICK MODE]" if args.quick else ""
    col_w = 13
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".meta.json")

    conditions = [(k, N) for k in [2, 3, 4, 5] for N in N_vals]
    jobs = [(k, N, n, n_trials, J_scale, alpha_vals, args.seed)
            for k, N in conditions]
    pool = ProcessPoolExecutor(args.workers)
    pbar = tqdm(zip(conditions, pool.map(run_condition, jobs)),
                total=len(conditions), desc="conditions", unit="cond")
    all_rows = []
    started = time.perf_counter()
    metadata = {
        "n_sources": n,
        "trials_per_condition": n_trials,
        "N_values": N_vals,
        "k_values": [2, 3, 4, 5],
        "alpha_values": list(alpha_vals),
        "J_scale": J_scale,
        "seed_base": args.seed,
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_unit": "trial",
        "methods": {"PC": "G-squared", "GES": "BDeu", "PCMCI": "G-squared"},
    }

    for (k, N), raw in pbar:
        pbar.set_postfix(k=k, N=N)
        rows = summarise_condition(
            raw, k=k, N=N, alpha_vals=alpha_vals,
            seed_base=args.seed, n_boot=args.bootstrap,
        )
        all_rows.extend(rows)
        metadata["elapsed_seconds"] = time.perf_counter() - started
        metadata["completed_conditions"] = len(all_rows) // 6
        write_checkpoint(checkpoint_path, metadata, all_rows)

        if k % 2 == 1:
            case_label = " [symmetry-protected]"
        elif k == 2:
            case_label = " [pairwise control]"
        else:
            case_label = " [finite-signal comparison]"

        def fmt(v):
            return f"{v:>{col_w}.5f}" if not np.isnan(v) else f"{'nan':>{col_w}}"

        for alpha in alpha_vals:
            by_alg = {
                row["algorithm"]: row for row in rows if row["alpha"] == alpha
            }
            tqdm.write(
                f"k={k} N={N:>5} alpha={alpha:.2f} "
                f"PC={fmt(by_alg['PC']['mean_recall']).strip()} "
                f"GES={fmt(by_alg['GES']['mean_recall']).strip()} "
                f"PCMCI={fmt(by_alg['PCMCI']['mean_recall']).strip()}"
                f"{case_label}"
            )

    pool.shutdown()
    write_csv(output_path, all_rows)
    metadata["elapsed_seconds"] = time.perf_counter() - started
    metadata["completed_conditions"] = len(conditions)
    write_checkpoint(checkpoint_path, metadata, all_rows)

    tqdm.write("")
    tqdm.write("=" * 72)
    tqdm.write(f"Wrote {output_path} and {checkpoint_path}{mode_tag}")
    tqdm.write("Key: for odd k, PC tracks the Type I floor and single-edge GES stalls.")
    tqdm.write("     At k=3, fixed-alpha PCMCI can escape after a false-positive PC1 seed;")
    tqdm.write("     the escape contracts when alpha is reduced. The k=2 control grows with N.")
    tqdm.write("=" * 72)
