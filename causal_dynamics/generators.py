"""Causal mechanisms. ``Generators`` gathers all of them; the others are its parts."""
from __future__ import annotations
import copy
import itertools
import math
import random
from dataclasses import dataclass
import numpy as np
from .measures import TOL, audit, cmi

__all__ = ["Generators", "GibbsModel", "DiscreteGenerator", "BinaryProcess",
           "available_processes"]


@dataclass(frozen=True)
class DiscreteGenerator:
    """Independent fair binary sources with a stochastic binary target.

    Args:
        rule: parity, majority, additive, product, or mixed.
        n_sources: Number of observed source bits (1 to 8).
        noise: Independent target flip probability (strictly between 0 and 0.5).
        coupling: Field strength for logistic rules; finite and positive.
    """
    rule: str = 'parity'
    n_sources: int = 3
    noise: float = 0.1
    coupling: float = 0.8

    def __post_init__(self):
        if self.rule not in ('parity','majority','additive','product','mixed'):
            raise ValueError('Unknown rule')
        if isinstance(self.n_sources,bool) or not isinstance(self.n_sources,int) or not 1 <= self.n_sources <= 8:
            raise ValueError('n_sources must be an integer from 1 to 8')
        if not 0 < self.noise < .5:
            raise ValueError('noise must be strictly between 0 and 0.5')
        if not math.isfinite(self.coupling) or not 0 < self.coupling <= 20:
            raise ValueError('coupling must be finite, positive and at most 20')
        if self.rule == 'majority' and self.n_sources % 2 == 0:
            raise ValueError('Majority requires an odd number of sources')

    def probability(self, sources):
        """Return P(Y=1 | sources); sources is a binary tuple of the declared size."""
        if len(sources)!=self.n_sources or any(x not in (0,1) for x in sources):
            raise ValueError('Expected one binary value per source')
        if self.rule in ('parity','majority'):
            bit=sum(sources)%2 if self.rule=='parity' else int(sum(sources)>self.n_sources/2)
            return 1-self.noise if bit else self.noise
        spins=[2*x-1 for x in sources]
        additive=sum(spins)/self.n_sources
        product=math.prod(spins)
        field=self.coupling*(additive if self.rule=='additive' else product if self.rule=='product' else product+.2*additive)
        logistic=1/(1+math.exp(-2*field))
        return self.noise+(1-2*self.noise)*logistic

    def population(self):
        """Enumerate normalized [(joint_state, probability), ...], target last."""
        result=[]
        for x in itertools.product((0,1),repeat=self.n_sources):
            q=self.probability(x)
            result.extend([(x+(0,),(1-q)/2**self.n_sources),(x+(1,),q/2**self.n_sources)])
        return result

    def sample(self, n_samples, seed=0):
        """Draw IID rows with a local RNG; columns are X1,...,Xn,Y."""
        if isinstance(n_samples,bool) or not isinstance(n_samples,int) or n_samples<1:
            raise ValueError('n_samples must be a positive integer')
        rng=random.Random(seed);rows=[]
        for _ in range(n_samples):
            x=tuple(rng.randrange(2) for _ in range(self.n_sources))
            rows.append(x+(int(rng.random()<self.probability(x)),))
        return rows

    def ground_truth(self):
        """Functional parent edges, independently checked by source flips."""
        edges=[]
        for i in range(self.n_sources):
            effect=max(abs(self.probability(x)-self.probability(x[:i]+(1-x[i],)+x[i+1:])) for x in itertools.product((0,1),repeat=self.n_sources))
            if effect>1e-13:edges.append((f'X{i+1}','Y',0))
        return edges

    def diagnostics(self):
        """Audit every subset of the functionally active sources."""
        parents=[int(a[1:])-1 for a,_,_ in self.ground_truth()]
        return audit(self.population(),parents,self.n_sources,[f'X{i+1}' for i in range(self.n_sources)]+['Y'])


# Definitions of the binary processes: four nodes, lag one, synchronous updates.
_NODES = ["V1", "V2", "V3", "V4"]
_STATES = list(itertools.product((0, 1), repeat=4))
_INDEX = {x: i for i, x in enumerate(_STATES)}
_TARGET = 3


def _cases():
    return [
        {"id": "kinetic_pairwise", "label": "Kinetic / additive", "family": "kinetic", "persistence": 0.65,
         "terms": [[[0], 0.6], [[1], -0.5]]},
        {"id": "kinetic_product", "label": "Kinetic / product", "family": "kinetic", "persistence": 0.65,
         "terms": [[[0, 1], 0.8]]},
        {"id": "kinetic_mixed", "label": "Kinetic / mixed", "family": "kinetic", "persistence": 0.65,
         "terms": [[[0, 1], 0.8], [[0], 0.18], [[1], 0.14]]},
        {"id": "boolean_parity", "label": "Boolean / parity", "family": "boolean", "persistence": 0.65,
         "rule": "parity", "error": 0.1},
        {"id": "boolean_majority", "label": "Boolean / majority", "family": "boolean", "persistence": 0.65,
         "rule": "majority", "error": 0.1},
        {"id": "redundant_drivers", "label": "Redundant drivers", "family": "correlated", "copy_error": 0.005,
         "rule": "additive"},
        {"id": "intermediate_cancellation", "label": "Intermediate CI zero", "family": "correlated", "copy_error": 0.1,
         "rule": "intermediate"},
        {"id": "sis_pairwise", "label": "SIS / pairwise", "family": "contagion", "recovery": 0.35,
         "import_probability": 0.04, "pair_rate": 0.35, "group_rate": 0.0,
         "edges": [[0, 1], [1, 2], [2, 3], [0, 3]], "triangles": []},
        {"id": "sis_simplicial", "label": "SIS / mixed simplicial", "family": "contagion", "recovery": 0.35,
         "import_probability": 0.04, "pair_rate": 0.15, "group_rate": 0.7,
         "edges": [[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]], "triangles": [[0, 1, 3], [1, 2, 3]]},
        {"id": "sis_group_only", "label": "SIS / group infection", "family": "contagion", "recovery": 0.35,
         "import_probability": 0.04, "pair_rate": 0.0, "group_rate": 0.9,
         "edges": [], "triangles": [[0, 1, 3], [1, 2, 3]]},
        {"id": "independent_dynamics", "label": "Independent null", "family": "null"},
    ]


def _probabilities(case, state):
    s = [2*x-1 for x in state]
    family = case["family"]
    if family == "null":
        return [0.5]*4
    if family in ("kinetic", "boolean"):
        p = [(1+case["persistence"]*s[i])/2 for i in range(3)]
        if family == "kinetic":
            field = math.fsum(c*math.prod(s[i] for i in group) for group, c in case["terms"])
            target = 1/(1+math.exp(-2*field))
        else:
            bit = sum(state[:3]) % 2 if case["rule"] == "parity" else int(sum(state[:3]) >= 2)
            target = 1-case["error"] if bit else case["error"]
        return p+[target]
    if family == "correlated":
        copy = 1-case["copy_error"] if state[0] else case["copy_error"]
        if case["rule"] == "additive":
            target = 1/(1+math.exp(-2*0.65*(s[1]+s[2])))
        else:
            target = (1+0.35*s[2]+0.45*s[1]*s[0]+0.10*s[0])/2
        return [0.5, copy, copy, target]
    if family != "contagion":
        raise ValueError(family)
    p = []
    for i in range(4):
        if state[i]:
            p.append(1-case["recovery"])
            continue
        pair_count = sum(state[b if a == i else a] for a, b in case["edges"] if i in (a, b))
        group_count = sum(math.prod(state[j] for j in tri if j != i)
                          for tri in case["triangles"] if i in tri)
        hazard = case["pair_rate"]*pair_count + case["group_rate"]*group_count
        p.append(1-(1-case["import_probability"])*math.exp(-hazard))
    return p


def _kernel(case):
    q = [_probabilities(case, x) for x in _STATES]
    if not all(0 < p < 1 for ps in q for p in ps):
        raise ValueError("Every transition probability must have full support")
    transition = [[math.prod(p if b else 1-p for b, p in zip(y, ps))
                   for y in _STATES] for ps in q]
    return q, transition


def _stationary(transition):
    pi = [1/len(_STATES)]*len(_STATES)
    for iteration in range(20000):
        nxt = [math.fsum(pi[i]*transition[i][j] for i in range(len(pi))) for j in range(len(pi))]
        norm = math.fsum(nxt)
        nxt = [p/norm for p in nxt]
        if sum(abs(a-b) for a, b in zip(pi, nxt)) < 1e-14:
            residual = sum(abs(math.fsum(nxt[i]*transition[i][j] for i in range(len(pi)))-nxt[j])
                           for j in range(len(pi)))
            return nxt, {"iterations": iteration+1, "stationarity_L1_residual": residual,
                         "minimum_stationary_probability": min(nxt)}
        pi = nxt
    raise ArithmeticError("Stationary distribution did not converge")


def _ground_truth(q):
    edges, responses = [], []
    for j in range(4):
        for i in range(4):
            effect = max(abs(q[idx][j]-q[_INDEX[x[:i]+(1-x[i],)+x[i+1:]]][j])
                         for idx, x in enumerate(_STATES))
            if effect > 1e-13:
                edges.append([_NODES[i], _NODES[j], 1])
                responses.append({"source": _NODES[i], "target": _NODES[j], "lag": 1,
                                  "max_controlled_probability_change": effect})
    return edges, responses


def _analyze(case):
    q, transition = _kernel(case)
    pi, convergence = _stationary(transition)
    edges, responses = _ground_truth(q)
    parents = [_NODES.index(a) for a, b, lag in edges if b == _NODES[_TARGET]]
    law = [(x+(y,), pi[k]*(q[k][_TARGET] if y else 1-q[k][_TARGET]))
           for k, x in enumerate(_STATES) for y in (0, 1)]
    diagnostic = audit(law, parents, 4, [n+"(t)" for n in _NODES]+["V4(t+1)"])
    candidate = [{"source": _NODES[i], "marginal_mi_bits": cmi(law, i, 4),
                  "full_past_cmi_bits": cmi(law, i, 4, tuple(j for j in range(4) if j != i))}
                 for i in range(4)]
    return {"id": case["id"], "label": case["label"], "family": case["family"], "mechanism": case,
            "true_lagged_edges": edges, "controlled_response_audit": responses,
            "target": "V4(t+1)", "true_target_parents": [_NODES[i]+"(t)" for i in parents],
            "stationary": convergence, "stationary_probabilities": pi,
            "target_diagnostics": diagnostic, "all_past_candidate_queries": candidate,
            "population_marginal_screen_target_recall": sum(candidate[i]["marginal_mi_bits"] > TOL for i in parents)/len(parents) if parents else None,
            "population_full_past_target_recall": sum(candidate[i]["full_past_cmi_bits"] > TOL for i in parents)/len(parents) if parents else None}


def _sample(case, rows, seed, pi=None):
    if rows < 2:
        raise ValueError("At least two time points required")
    rng = random.Random(seed)
    if pi is None:
        pi, _ = _stationary(_kernel(case)[1])
    u, cum = rng.random(), 0.0
    state = _STATES[-1]
    for x, p in zip(_STATES, pi):
        cum += p
        if u <= cum:
            state = x
            break
    data = [state]
    for _ in range(rows-1):
        state = tuple(int(rng.random() < p) for p in _probabilities(case, state))
        data.append(state)
    return data


class BinaryProcess:
    """A four-node synchronous binary process initialized at stationarity.

    Args:
        name: A name returned by available_processes().
        persistence: Optional driver persistence in [0,1), for kinetic/Boolean cases.

    Other model parameters are fixed and documented for this initial release.
    The time step is one; arbitrary delays and continuous-time integration are not implemented.
    """
    def __init__(self, name='kinetic_product', *, persistence=None):
        registry={case['id']:case for case in _cases()}
        if name not in registry:raise ValueError('Unknown process: '+str(name))
        self._case=copy.deepcopy(registry[name])
        if persistence is not None:
            if self._case['family'] not in ('kinetic','boolean'):
                raise ValueError('persistence applies only to kinetic and Boolean drivers')
            if not 0 <= persistence < 1:raise ValueError('persistence must be in [0,1)')
            self._case['persistence']=persistence

    @property
    def parameters(self):
        """Return an independent copy of the complete mechanism definition."""
        return copy.deepcopy(self._case)

    def sample(self, n_samples, seed=0):
        """Return ordered V1,...,V4 rows, starting at numerical stationarity."""
        if isinstance(n_samples,bool) or not isinstance(n_samples,int) or n_samples<2:
            raise ValueError('n_samples must be an integer of at least two')
        return _sample(self._case,n_samples,seed)

    def population(self):
        """Return the stationary law of (V1(t),...,V4(t),V4(t+1))."""
        q,transition=_kernel(self._case)
        pi,_=_stationary(transition)
        return [(x+(y,),pi[k]*(q[k][3] if y else 1-q[k][3])) for k,x in enumerate(_STATES) for y in (0,1)]

    def ground_truth(self):
        """Return all functional lag-one links as (source,target,lag) tuples."""
        q,_=_kernel(self._case)
        return [tuple(edge) for edge in _ground_truth(q)[0]]

    def diagnostics(self):
        """Return target-parent diagnostics, stationary law and convergence metadata."""
        return _analyze(self._case)


def available_processes():
    """Return names of the eleven implemented fixed mechanism templates."""
    return tuple(case['id'] for case in _cases())


def states(n: int) -> np.ndarray:
    """All 2**n configurations of n sources with values -1 and +1."""
    return np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)))


def target_probability(field):
    """P(Y = +1) for a given target field."""
    return 1.0 / (1.0 + np.exp(-2.0 * field))


def joint_law(field: np.ndarray, prior) -> np.ndarray:
    """Exact P(x, y): one row per source state, columns y = -1 and y = +1."""
    p_plus = target_probability(field)
    return np.column_stack((1.0 - p_plus, p_plus)) * prior


class GibbsModel:
    """Independent +1/-1 sources and a target with interactions of one order k.

    The target field sums one coupling times the product of the sources, over
    every group of k - 1 sources. The order k counts the target, so k = 2 is
    the usual pairwise model.
    """

    def __init__(self, n: int, k: int, couplings):
        self.n, self.couplings = n, couplings
        self.groups = [list(g) for g in itertools.combinations(range(n), k - 1)]

    def field(self, x: np.ndarray) -> np.ndarray:
        total = np.zeros(len(x))
        for coupling, group in zip(self.couplings, self.groups):
            total += coupling * np.prod(x[:, group], axis=1)
        return total

    def law(self) -> np.ndarray:
        return joint_law(self.field(states(self.n)), 1.0 / 2**self.n)

    def sample(self, size: int, seed: int) -> np.ndarray:
        """Independent rows (X1, ..., Xn, Y), used by PC and GES."""
        rng = np.random.default_rng(seed)
        x = rng.choice([-1, 1], size=(size, self.n)).astype(float)
        y = np.where(rng.random(size) < target_probability(self.field(x)), 1.0, -1.0)
        return np.column_stack((x, y))

    def sample_in_time(self, size: int, seed: int) -> np.ndarray:
        """Time series in which Y(t) depends on X(t-1), used by PCMCI."""
        rng = np.random.default_rng(seed)
        data = np.zeros((size, self.n + 1))
        previous = rng.choice([-1, 1], size=self.n).astype(float)
        for t in range(size):
            current = rng.choice([-1, 1], size=self.n).astype(float)
            field = sum(c * float(np.prod(previous[g]))
                        for c, g in zip(self.couplings, self.groups))
            data[t, :self.n] = current
            data[t, self.n] = 1.0 if rng.random() < target_probability(field) else -1.0
            previous = current
        return data


class Generators:
    """All mechanisms of the repository, in one place.

    ``gibbs``, ``discrete`` and ``temporal`` return a model that can be sampled.
    The other methods return an exact joint law, ready for ``Measures``: one row
    per source state, with columns Y = -1 and Y = +1.
    """

    SCALE = 0.2  # couplings are drawn between -SCALE and +SCALE
    NOISE = 0.08  # uniform part of the mixtures, so that every state is possible

    @staticmethod
    def gibbs(n, k, couplings):
        """Independent sources and one interaction order k. See ``GibbsModel``."""
        return GibbsModel(n, k, couplings)

    @staticmethod
    def discrete(rule="parity", **options):
        """Parity, majority, additive, product or mixed. See ``DiscreteGenerator``."""
        return DiscreteGenerator(rule, **options)

    @staticmethod
    def temporal(name="kinetic_product", **options):
        """A binary process that evolves in time. See ``BinaryProcess``."""
        return BinaryProcess(name, **options)

    @classmethod
    def isolated_interaction(cls, k, rng):
        """One interaction of order k among 4 independent sources."""
        x = states(4)
        coupling = rng.uniform(-cls.SCALE, cls.SCALE)
        return joint_law(coupling * np.prod(x[:, :k - 1], axis=1), 1.0 / len(x))

    @classmethod
    def separate_blocks(cls, rng):
        """Three separate blocks (k = 3, 4, 5) among 9 independent sources."""
        x = states(9)
        field = np.zeros(len(x))
        for block in ([0, 1], [2, 3, 4], [5, 6, 7, 8]):
            field += rng.uniform(-cls.SCALE, cls.SCALE) * np.prod(x[:, block], axis=1)
        return joint_law(field, 1.0 / len(x))

    @staticmethod
    def correlated_sources(rng):
        """9 sources that tend to agree, each with the same pull on the target."""
        x = states(9)
        source_coupling, target_coupling = rng.uniform(0.18, 0.22), rng.uniform(0.15, 0.25)
        energy = sum(source_coupling * x[:, i] * x[:, j]
                     for i, j in itertools.combinations(range(9), 2))
        prior = np.exp(energy - energy.max())
        return joint_law(target_coupling * x.sum(axis=1), (prior / prior.sum())[:, None])

    @classmethod
    def mixture(cls, copy_weight, parity_weight, additive_weight):
        """Mixture of a copy, a parity and an additive mechanism with 3 sources."""
        x = states(3)
        agree = np.abs(x.sum(axis=1)) == 3
        copied = 0.5 * np.column_stack((agree & (x[:, 0] < 0), agree & (x[:, 0] > 0)))
        odd = (x > 0).sum(axis=1) % 2
        parity = np.column_stack((odd == 0, odd == 1)) / 8
        p_plus = (1 + x @ [0.25, 0.30, 0.35]) / 2
        additive = np.column_stack((1 - p_plus, p_plus)) / 8
        return sum(weight * ((1 - cls.NOISE) * law + cls.NOISE / 16) for weight, law in
                   ((copy_weight, copied), (parity_weight, parity), (additive_weight, additive)))
