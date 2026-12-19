"""Information measures, in bits. ``Measures`` gathers them for one law.

The functions below the class accept any finite law and work with the standard
library; ``audit`` tests every parent given every group of the others.
"""
from __future__ import annotations
import itertools
import math
from collections import defaultdict
import numpy as np

TOL = 1e-10


class Measures:
    """All information measures of one exact law, in bits.

    Args:
        law: An array from ``Generators`` or the output of ``model.population()``,
            with binary variables and the target in the last position.
    """

    def __init__(self, law):
        if not isinstance(law, np.ndarray):
            pairs = list(law)
            law = np.zeros((2,) * len(pairs[0][0]))
            for state, p in pairs:
                law[tuple(state)] += p
        self.n = int(np.log2(law.size)) - 1
        if self.n < 1 or law.size != 2 ** (self.n + 1):
            raise ValueError("Expected at least one binary source and a binary target")
        if law.min() < 0 or not math.isclose(law.sum(), 1, abs_tol=1e-9):
            raise ValueError("The law must be nonnegative and sum to one")
        self.tensor = law.reshape((2,) * (self.n + 1))
        self.cache: dict[tuple[int, ...], float] = {(): 0.0}

    def entropy(self, keep) -> float:
        key = tuple(sorted(keep))
        if key not in self.cache:
            drop = tuple(i for i in range(self.n + 1) if i not in key)
            marginal = self.tensor.sum(axis=drop) if drop else self.tensor
            positive = marginal[marginal > 0]
            self.cache[key] = float(-np.sum(positive * np.log2(positive)))
        return self.cache[key]

    def total(self) -> float:
        """I(X1, ..., Xn; Y)."""
        sources = range(self.n)
        return (self.entropy(sources) + self.entropy((self.n,))
                - self.entropy(range(self.n + 1)))

    def conditional(self, i: int, given=()) -> float:
        """I(Xi; Y | given)."""
        z, y = tuple(given), self.n
        return (self.entropy((i,) + z) + self.entropy((y,) + z)
                - self.entropy((i, y) + z) - self.entropy(z))

    def given_others(self, i: int, group=None) -> float:
        """I(Xi; Y | the other sources of the group); all sources by default."""
        group = range(self.n) if group is None else group
        return self.conditional(i, [j for j in group if j != i])

    def profile(self) -> np.ndarray:
        """Sum of given_others over a group, averaged over groups of each size."""
        return np.asarray([
            np.mean([sum(self.given_others(i, group) for i in group)
                     for group in itertools.combinations(range(self.n), size)])
            for size in range(1, self.n + 1)
        ])

    def faithfulness(self) -> float:
        """F: what each source says about Y on its own, summed over sources."""
        return sum(self.conditional(i) for i in range(self.n))

    def minimality(self) -> float:
        """M: what each source adds once all the others are known, summed."""
        return sum(self.given_others(i) for i in range(self.n))

    def omega_d(self) -> float:
        """Omega_D = F - M. Negative: synergy. Positive: redundancy."""
        return self.faithfulness() - self.minimality()

    def margin(self, parents=None) -> float:
        """Smallest contribution of a true parent (all sources by default)."""
        return min(self.given_others(i) for i in (range(self.n) if parents is None else parents))


def cmi(law, source, target, conditioning=()):
    """CMI from a normalized finite law [(state, probability), ...]."""
    joint, xz, yz, zz = (defaultdict(float) for _ in range(4))
    for state, p in law:
        if p <= 0:
            continue
        z = tuple(state[i] for i in conditioning)
        x, y = state[source], state[target]
        joint[x, y, z] += p
        xz[x, z] += p
        yz[y, z] += p
        zz[z] += p
    value = math.fsum(p * math.log2(p * zz[z] / (xz[x, z] * yz[y, z]))
                      for (x, y, z), p in joint.items())
    if value < -1e-12:
        raise ArithmeticError("Negative CMI: " + str(value))
    return max(0.0, value)


def mutual_information(law, sources, target):
    """Aggregate sources into one variable; supports an empty source set."""
    packed = [(tuple([tuple(s[i] for i in sources), s[target]]), p)
              for s, p in law]
    return cmi(packed, 0, 1)



def omega_d(law, sources, target):
    """Compute the proposed endpoint balance Omega D, in bits.

    Args:
        law: Finite normalized law as (joint_state, probability) pairs.
        sources: Indices of the declared source variables.
        target: Index of the target variable.

    Returns:
        Sum of marginal source-target mutual informations minus the sum
        conditioned on every other declared source. Sources are supplied,
        not inferred. The empty source set returns zero.

    This signed information balance is associated with faithfulness and
    minimality diagnostics; its sign alone does not certify either condition.
    Only endpoint queries are evaluated, rather than the full subset audit.
    """
    law=list(law)
    sources=tuple(sorted(set(sources)))
    if not law or target in sources:
        raise ValueError('A nonempty law and disjoint sources/target are required')
    width=len(law[0][0])
    if not isinstance(target,int) or not 0 <= target < width or any(not isinstance(i,int) or not 0 <= i < width for i in sources):
        raise ValueError('Source and target indices must be valid integers')
    if any(len(state)!=width or not math.isfinite(p) or p<0 for state,p in law):
        raise ValueError('Joint states must have equal length and probabilities must be finite and nonnegative')
    if not math.isclose(math.fsum(p for _,p in law),1,rel_tol=0,abs_tol=1e-12):
        raise ValueError('The law must be normalized')
    return math.fsum(cmi(law,i,target)-cmi(law,i,target,tuple(j for j in sources if j!=i)) for i in sources)


def audit(law, parents, target, names=None, thresholds=(1e-6, 1e-4, 1e-2)):
    parents = tuple(sorted(set(parents)))
    if target in parents:
        raise ValueError("The target column cannot also be a source column")
    if not math.isclose(math.fsum(p for _, p in law), 1, abs_tol=1e-12):
        raise ValueError("The finite law must be normalized")
    if any(p < 0 or not math.isfinite(p) for _, p in law):
        raise ValueError("Probabilities must be finite and nonnegative")
    names = names or [str(i) for i in range(len(law[0][0]))]
    rows, parent_rows = [], []
    for i in parents:
        others = tuple(j for j in parents if j != i)
        values = []
        for k in range(len(parents)):
            for z in itertools.combinations(others, k):
                v = cmi(law, i, target, z)
                row = {"parent": names[i], "conditioning": [names[j] for j in z],
                       "depth": k, "cmi_bits": v}
                values.append(row)
                rows.append(row)
        smallest = min(r["cmi_bits"] for r in values)
        parent_rows.append({"parent": names[i], "marginal_mi_bits": values[0]["cmi_bits"],
                            "minimality_margin_bits": values[-1]["cmi_bits"],
                            "local_faithfulness_margin_bits": smallest,
                            "minimizing_sets": [r["conditioning"] for r in values
                                                if abs(r["cmi_bits"]-smallest) < TOL],
                            "first_visible_depth_at_tolerance": next(
                                (r["depth"] for r in values if r["cmi_bits"] > TOL), None)})
    n = len(parents)
    total = mutual_information(law, parents, target)
    F = math.fsum(r["marginal_mi_bits"] for r in parent_rows)
    M = math.fsum(r["minimality_margin_bits"] for r in parent_rows)
    ladder = []
    for k in range(n):
        layer = [r["cmi_bits"] for r in rows if r["depth"] == k]
        ladder.append({"depth": k, "query_count": len(layer),
                       "mean_cmi_bits": math.fsum(layer)/len(layer),
                       "minimum_cmi_bits": min(layer),
                       "fraction_at_or_below_numerical_tolerance": sum(v <= TOL for v in layer)/len(layer)})
    threshold_profiles = []
    for tau in thresholds:
        layer_fractions = [sum(r["cmi_bits"] <= tau for r in rows if r["depth"] == k)
                           / sum(r["depth"] == k for r in rows) for k in range(n)]
        threshold_profiles.append({"threshold_bits": tau,
                                   "fraction_below_by_depth": layer_fractions,
                                   "equal_depth_fraction_below": math.fsum(layer_fractions)/n if n else None})
    return {"scope": "known true parents; all subsets of the other true parents; not global faithfulness",
            "number_of_parents": n, "query_count": len(rows),
            "numerical_tolerance_bits": TOL, "total_target_information_bits": total,
            "F_bits": F, "M_bits": M, "omega_D_bits": F-M,
            "B_FM": (F-M)/(F+M) if F+M > TOL else None,
            "f_normalized": F/(n*total) if n and total > TOL else None,
            "m_normalized": M/(n*total) if n and total > TOL else None,
            "local_faithfulness_floor_bits": min((r["local_faithfulness_margin_bits"] for r in parent_rows), default=None),
            "minimality_floor_bits": min((r["minimality_margin_bits"] for r in parent_rows), default=None),
            "equal_depth_mean_cmi_bits": math.fsum(r["mean_cmi_bits"] for r in ladder)/n if n else None,
            "parent_audits": parent_rows, "conditioning_ladder": ladder,
            "threshold_profiles": threshold_profiles, "all_queries": rows}
