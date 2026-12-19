"""Nine-source mechanisms behind the opposite conditioning profiles.

Synergy-dominated arm: three disjoint source blocks of sizes 2, 3 and 4 regulate
one target (interaction orders k=3,4,5 counting the target), with independent
sources. Redundancy-dominated arm: a ferromagnetic pairwise source prior with a
target field that is linear in the sources. Both use the leave-one-out profile
averaged over source subsystems, computed by exact enumeration.
"""

from __future__ import annotations

import itertools

import numpy as np


N_SOURCES = 9
BETA = 1.0
TARGET_SCALE = 0.20
N_DRAWS = 8
SEED = 20260818


def states(n: int) -> np.ndarray:
    return np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)))


X = states(N_SOURCES)


def monomial(subset: tuple[int, ...]) -> np.ndarray:
    return np.prod(X[:, subset], axis=1)


def conditional_target(field: np.ndarray) -> np.ndarray:
    p_plus = 1.0 / (1.0 + np.exp(-2.0 * BETA * field))
    return np.column_stack((1.0 - p_plus, p_plus))


def sparse_exclusive_joint(rng: np.random.Generator) -> np.ndarray:
    """Disjoint k=3,4,5 source-target blocks; no pairwise target term."""
    blocks = ((0, 1), (2, 3, 4), (5, 6, 7, 8))
    field = np.zeros(len(X))
    for block in blocks:
        coupling = rng.uniform(-TARGET_SCALE, TARGET_SCALE)
        field += coupling * monomial(block)
    return conditional_target(field) / len(X)


def pairwise_redundant_joint(
    rng: np.random.Generator,
    source_coupling_range: tuple[float, float] = (0.18, 0.22),
    target_coupling_range: tuple[float, float] = (0.15, 0.25),
) -> np.ndarray:
    """Finite correlated-copy control with only pairwise source couplings.

    The source layer is a Curie--Weiss ferromagnet and the time-ordered target
    kernel is linear in the sources.  Every source--target coefficient is
    active, while increasing source agreement makes each source nearly
    predictable from the remaining parents and contracts the top-rung CMI.
    """
    source_coupling = rng.uniform(*source_coupling_range)
    target_coupling = rng.uniform(*target_coupling_range)

    source_energy = np.zeros(len(X))
    for pair in itertools.combinations(range(N_SOURCES), 2):
        source_energy += source_coupling * monomial(pair)
    source_energy -= source_energy.max()
    qx = np.exp(source_energy)
    qx /= qx.sum()

    field = target_coupling * X.sum(axis=1)
    return qx[:, None] * conditional_target(field)


def entropy_cache(joint: np.ndarray):
    tensor = joint.reshape((2,) * (N_SOURCES + 1))
    cache: dict[tuple[int, ...], float] = {(): 0.0}

    def entropy(keep) -> float:
        key = tuple(sorted(keep))
        if key not in cache:
            drop = tuple(i for i in range(N_SOURCES + 1) if i not in key)
            marginal = tensor.sum(axis=drop) if drop else tensor
            positive = marginal[marginal > 0.0]
            cache[key] = float(-np.sum(positive * np.log2(positive)))
        return cache[key]

    return entropy


def cmi_profile_full(joint: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Uniform-subsystem average of the leave-one-out M profile."""
    entropy = entropy_cache(joint)
    y = N_SOURCES
    profile = []
    full_parent_values = []
    for source_count in range(1, N_SOURCES + 1):
        subsystem_values = []
        for source_set in itertools.combinations(range(N_SOURCES), source_count):
            total = 0.0
            for i in source_set:
                z = tuple(j for j in source_set if j != i)
                iz = (i,) + z
                yz = (y,) + z
                iyz = (i, y) + z
                value = entropy(iz) + entropy(yz) - entropy(iyz) - entropy(z)
                total += value
                if source_count == N_SOURCES:
                    full_parent_values.append(value)
            subsystem_values.append(total)
        profile.append(float(np.mean(subsystem_values)))

    sources = tuple(range(N_SOURCES))
    total_information = (
        entropy(sources) + entropy((y,))
        - entropy(tuple(range(N_SOURCES + 1)))
    )
    source_pair_mi = []
    for i, j in itertools.combinations(range(N_SOURCES), 2):
        source_pair_mi.append(
            entropy((i,)) + entropy((j,)) - entropy((i, j))
        )
    raw_profile = np.asarray(profile)
    return (
        raw_profile,
        raw_profile / total_information,
        float(np.min(full_parent_values)),
        float(np.mean(source_pair_mi)),
        float(total_information),
    )


def run_family(generator, draws: int = N_DRAWS):
    profiles = []
    raw_profiles = []
    margins = []
    source_mis = []
    total_information = []
    rng = np.random.default_rng(SEED)
    for _ in range(draws):
        raw, profile, margin, source_mi, total = cmi_profile_full(generator(rng))
        raw_profiles.append(raw)
        profiles.append(profile)
        margins.append(margin)
        source_mis.append(source_mi)
        total_information.append(total)
    profiles = np.vstack(profiles)
    raw_profiles = np.vstack(raw_profiles)
    return {
        "mean": profiles.mean(axis=0),
        "std": profiles.std(axis=0),
        "raw_mean": raw_profiles.mean(axis=0),
        "raw_std": raw_profiles.std(axis=0),
        "monotone_increasing_fraction": float(
            np.mean(np.all(np.diff(profiles, axis=1) >= -1e-12, axis=1))
        ),
        "monotone_decreasing_fraction": float(
            np.mean(np.all(np.diff(profiles, axis=1) < 0.0, axis=1))
        ),
        "margin_mean": float(np.mean(margins)),
        "margin_std": float(np.std(margins)),
        "margin_min": float(np.min(margins)),
        "source_mi": float(np.mean(source_mis)),
        "total_information_mean": float(np.mean(total_information)),
    }
