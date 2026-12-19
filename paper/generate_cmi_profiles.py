"""Regenerate the conditioning profiles used in the paper.

The first figure uses one isolated interaction of order k: independent
Rademacher sources and a conditional Gibbs target.  The second figure contrasts a representative synergy-dominant
profile with a pairwise-correlated-source, linear-target extension.
The margins of causal minimality for the same draws are also stored.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mechanisms as mechanism


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Palatino Linotype",
    "mathtext.it": "Palatino Linotype:italic",
    "mathtext.bf": "Palatino Linotype:bold",
    "axes.unicode_minus": False,
})


ROOT = Path(__file__).resolve().parent
N_SOURCES = 4
N_DRAWS = 40
SEED = 20260818
BETA = 1.0
TARGET_SCALE = 0.2


def states(n: int) -> np.ndarray:
    return np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)))


X = states(N_SOURCES)


def monomial(x: np.ndarray, subset: tuple[int, ...]) -> np.ndarray:
    return np.prod(x[:, subset], axis=1)


def conditional_target(field: np.ndarray) -> np.ndarray:
    """Return P(y|x), with y axis ordered as (-1,+1)."""
    p_plus = 1.0 / (1.0 + np.exp(-2.0 * BETA * field))
    return np.column_stack((1.0 - p_plus, p_plus))


def pure_joint(k: int, rng: np.random.Generator) -> np.ndarray:
    """One isolated order-k source--target interaction.

    This is the clean accessibility control used in the original figure: the
    only active hyperedge contains ``k - 1`` sources and the target.
    """
    field = np.zeros(len(X))
    subset = tuple(range(k - 1))
    field += rng.uniform(-TARGET_SCALE, TARGET_SCALE) * monomial(X, subset)
    return conditional_target(field) / len(X)


def entropy_cache(joint: np.ndarray):
    tensor = joint.reshape((2,) * (N_SOURCES + 1))
    cache: dict[tuple[int, ...], float] = {(): 0.0}

    def entropy(keep) -> float:
        key = tuple(sorted(keep))
        if key not in cache:
            drop = tuple(i for i in range(N_SOURCES + 1) if i not in key)
            marginal = tensor.sum(axis=drop) if drop else tensor
            positive = marginal[marginal > 0]
            cache[key] = float(-np.sum(positive * np.log2(positive)))
        return cache[key]

    return entropy


def cmi_profile(joint: np.ndarray) -> np.ndarray:
    """Uniform-subsystem average of the leave-one-out M profile.

    For each r-source subsystem S_r, every source is moved in turn to the
    principal CMI argument and the other r-1 sources form its conditioning set.
    The metric itself contains one sum; the displayed curve averages its value
    uniformly over the possible r-source subsystems so that it is invariant to
    an arbitrary ordering of source labels.
    """
    entropy = entropy_cache(joint)
    y = N_SOURCES
    profile = []
    for source_count in range(1, N_SOURCES + 1):
        subsystem_values = []
        for source_set in itertools.combinations(range(N_SOURCES), source_count):
            total = 0.0
            for i in source_set:
                z = tuple(j for j in source_set if j != i)
                iz = (i,) + z
                yz = (y,) + z
                iyz = (i, y) + z
                total += entropy(iz) + entropy(yz) - entropy(iyz) - entropy(z)
            subsystem_values.append(total)
        profile.append(float(np.mean(subsystem_values)))
    return np.asarray(profile)


def total_mutual_information(joint: np.ndarray) -> float:
    """Return I(X_1,...,X_n;Y) in bits."""
    entropy = entropy_cache(joint)
    sources = tuple(range(N_SOURCES))
    target = (N_SOURCES,)
    full_system = tuple(range(N_SOURCES + 1))
    return entropy(sources) + entropy(target) - entropy(full_system)


def minimality_margin(joint: np.ndarray, active_parents=None) -> float:
    entropy = entropy_cache(joint)
    y = N_SOURCES
    values = []
    parents = range(N_SOURCES) if active_parents is None else active_parents
    for i in parents:
        z = tuple(j for j in range(N_SOURCES) if j != i)
        values.append(
            entropy((i,) + z) + entropy((y,) + z)
            - entropy((i, y) + z) - entropy(z)
        )
    return float(np.min(values))


def run_family(generator, rng: np.random.Generator, active_parents=None):
    profiles = []
    normalized_profiles = []
    margins = []
    for _ in range(N_DRAWS):
        joint = generator(rng)
        profile = cmi_profile(joint)
        total_information = total_mutual_information(joint)
        if total_information <= 0.0:
            raise ValueError("I(X;Y) must be positive for profile normalization")
        profiles.append(profile)
        normalized_profiles.append(profile / total_information)
        margins.append(minimality_margin(joint, active_parents))
    profiles = np.vstack(profiles)
    normalized_profiles = np.vstack(normalized_profiles)
    margins = np.asarray(margins)
    return (
        profiles.mean(axis=0), profiles.std(axis=0),
        normalized_profiles.mean(axis=0), normalized_profiles.std(axis=0),
        float(margins.mean()), float(margins.std()), float(margins.min()),
    )


def make_pure_order_figure(results) -> None:
    """Restore the compact 2x2 accessibility-threshold figure."""
    manuscript_red = "#D0021B"
    spans = np.arange(N_SOURCES) + 2
    panel_limits = {2: 1.10, 3: 2.20, 4: 3.30, 5: 4.40}

    fig, axes = plt.subplots(2, 2, figsize=(3.35, 2.55))
    for panel, (axis, k) in enumerate(zip(axes.ravel(), (2, 3, 4, 5))):
        _, _, normalized_mean, normalized_std, _, _, _ = results[f"pure k={k}"]
        axis.bar(
            spans, normalized_mean, yerr=normalized_std, width=0.76,
            color=manuscript_red,
            alpha=0.95,
            error_kw={
                "ecolor": manuscript_red,
                "elinewidth": 0.65,
                "capsize": 1.5,
                "alpha": 0.75,
            },
        )
        axis.set_title(fr"interaction order $k={k}$", fontsize=7.5, pad=1.5)
        axis.set_xticks(spans)
        axis.set_ylim(0.0, panel_limits[k])
        axis.tick_params(labelsize=6.3, length=2)
        axis.spines[["top", "right"]].set_visible(False)
        if panel // 2 == 1:
            axis.set_xlabel(r"system size $r+1$", fontsize=6.5)

    fig.text(
        0.005, 0.51, r"$\langle\sum_i \mathrm{CMI}_i\rangle/I(\mathbf{X};Y)$",
        rotation=90, va="center", fontsize=6.7,
    )
    fig.tight_layout(rect=(0.045, 0.0, 1.0, 1.0), pad=0.45, h_pad=0.65, w_pad=0.55)
    fig.savefig(ROOT / "figures" / "pure_cmi_orders.pdf", bbox_inches="tight")


def make_mechanism_figure(results) -> None:
    """Plot separate synergy- and redundancy-dominant CMI trajectories."""
    manuscript_red = "#D0021B"
    profile_sizes = np.arange(mechanism.N_SOURCES) + 2
    synergy_mean = results["synergy"]["mean"]
    synergy_std = results["synergy"]["std"]
    redundancy_mean = results["redundancy"]["mean"]
    redundancy_std = results["redundancy"]["std"]

    fig, (synergy_axis, redundancy_axis) = plt.subplots(
        1, 2, figsize=(3.35, 1.62), sharex=True, sharey=False
    )
    synergy_axis.errorbar(
        profile_sizes, synergy_mean, yerr=synergy_std,
        color=manuscript_red, lw=1.25, ls="-", marker="o", ms=2.3,
        elinewidth=0.55, capsize=1.3,
    )
    redundancy_axis.errorbar(
        profile_sizes, redundancy_mean, yerr=redundancy_std,
        color=manuscript_red, lw=1.25, ls="-", marker="o", ms=2.3,
        elinewidth=0.55, capsize=1.3,
    )
    for title, axis in (
        ("synergy-dominant", synergy_axis),
        ("redundancy-dominant", redundancy_axis),
    ):
        axis.set_xlabel(r"system size $r+1$", fontsize=6.3)
        axis.set_title(title, fontsize=7.2, pad=2)
        axis.set_xticks((2, 4, 6, 8, 10))
        axis.tick_params(labelsize=6.2, length=2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18, linewidth=0.5)
    synergy_axis.set_ylim(0.0, 3.80)
    redundancy_axis.set_ylim(0.0, 0.85)
    synergy_axis.set_ylabel(r"$M_r/I(\mathbf{X};Y)$", fontsize=6.5)
    fig.text(
        0.50, 0.995,
        r"source subsystems $\mathbf{S}_r$",
        ha="center", va="top", fontsize=7.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), pad=0.45, w_pad=0.65)
    fig.savefig(ROOT / "figures" / "mechanism_profiles_causal.pdf", bbox_inches="tight")


def main() -> None:
    rng = np.random.default_rng(SEED)
    results = {}
    for k in (2, 3, 4, 5):
        results[f"pure k={k}"] = run_family(
            lambda r, kk=k: pure_joint(kk, r), rng,
            active_parents=range(k - 1),
        )

    mechanism_results = {
        "synergy": mechanism.run_family(
            mechanism.sparse_exclusive_joint, draws=N_DRAWS
        ),
        "redundancy": mechanism.run_family(
            mechanism.pairwise_redundant_joint, draws=N_DRAWS
        ),
    }
    synergy_profile = mechanism_results["synergy"]["mean"]
    redundancy_profile = mechanism_results["redundancy"]["mean"]
    if not np.all(np.diff(synergy_profile) >= -1e-12):
        raise ValueError("Displayed synergy-dominant mean profile is not nondecreasing")
    if not np.all(np.diff(redundancy_profile) < 0.0):
        raise ValueError("Displayed redundancy-dominant mean profile is not decreasing")

    out_csv = ROOT / "results" / "cmi_profiles_causal.csv"
    out_csv.parent.mkdir(exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "family", "source_set_size", "mean_M_bits", "std_M_bits",
            "mean_M_over_total_mi", "std_M_over_total_mi",
        ))
        for family, (mean, std, normalized_mean, normalized_std, _, _, _) in results.items():
            for size, (mu, sd, normalized_mu, normalized_sd) in enumerate(
                zip(mean, std, normalized_mean, normalized_std)
            ):
                writer.writerow((
                    family, size + 1, f"{mu:.10g}", f"{sd:.10g}",
                    f"{normalized_mu:.10g}", f"{normalized_sd:.10g}",
                ))
        for family, values in (
            ("sparse exclusive k=3,4,5", mechanism_results["synergy"]),
            ("pairwise correlated-copy", mechanism_results["redundancy"]),
        ):
            for size, (mu, sd, normalized_mu, normalized_sd) in enumerate(zip(
                values["raw_mean"], values["raw_std"],
                values["mean"], values["std"],
            )):
                writer.writerow((
                    family, size + 1, f"{mu:.10g}", f"{sd:.10g}",
                    f"{normalized_mu:.10g}", f"{normalized_sd:.10g}",
                ))

    with (ROOT / "results" / "minimality_margin.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("family", "mean_bits", "std_bits", "smallest_draw_bits"))
        for k in (2, 3, 4, 5):
            writer.writerow((f"isolated k={k}", *(
                f"{v:.10g}" for v in results[f"pure k={k}"][4:])))
        for family, key in (("sparse exclusive k=3,4,5", "synergy"),
                            ("pairwise correlated copy", "redundancy")):
            writer.writerow((family, *(
                f"{mechanism_results[key][f'margin_{s}']:.10g}"
                for s in ("mean", "std", "min"))))

    (ROOT / "figures").mkdir(exist_ok=True)
    make_pure_order_figure(results)
    make_mechanism_figure(mechanism_results)
    print(out_csv)
    for family, (mean, _, _, _, margin_mean, margin_std, margin_min) in results.items():
        print(f"{family:18s}: " + " ".join(f"{value:.5f}" for value in mean))
        print(
            f"{'':18s}  min_i full CMI = {margin_mean:.6f} +/- {margin_std:.6f}; "
            f"smallest draw = {margin_min:.6f}"
        )
    for family, values in mechanism_results.items():
        print(f"{family:18s}: " + " ".join(f"{value:.5f}" for value in values["mean"]))
        print(
            f"{'':18s}  min_i full CMI = {values['margin_mean']:.6f}; "
            f"smallest draw = {values['margin_min']:.6f}"
        )


if __name__ == "__main__":
    main()
