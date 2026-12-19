# Causal Dynamics Generators

Code and data for [*Shaking the causal tree: On the faithfulness and minimality assumptions beyond pairwise interactions*](https://arxiv.org/abs/2203.10665v3), by Tiago Martinelli, Diogo O. Soares-Pinto and Francisco A. Rodrigues. The repository also has a small Python library to build causal mechanisms and look at the information they carry.

**New here?** Read [the idea in two minutes](#the-idea-in-two-minutes), then choose a path:

- [Reproduce the paper](#reproduce-the-paper): four commands, one for each experiment.
- [Use the library](#use-the-library): create your own mechanisms and measure them.

## What is in each folder

```text
causal-information-benchmark/
│
├── README.md                   you are here
│
├── causal_dynamics/            THE BUILDING BLOCKS
│   ├── generators.py             class Generators: every mechanism
│   └── measures.py               class Measures: every information measure
│
├── paper/                      THE PAPER
│   ├── experiments.py            calls the two classes above and runs everything
│   ├── requirements.txt          what to install first
│   └── results/                  the published numbers
│
└── docs/                       source of the documentation website
```

The flow is always the same:

```text
Generators  ──>  a mechanism  ──>  Measures  ──>  information, in bits
                      │
                      └──>  samples  ──>  PC, GES, PCMCI  ──>  causes found
```

## The idea in two minutes

Suppose some sources X₁, X₂, ... influence a target Y, and we only see data. How do we find out which sources are real causes? Most methods rely on two assumptions:

- **Faithfulness:** if a source causes Y, the data show a dependence between them, whichever other sources we take into account.
- **Minimality:** no cause is superfluous. If we remove one, the description of Y gets worse.

Now take two fair coins and let Y say whether they landed on different sides (XOR). Each coin alone tells you nothing about Y, yet both are causes, and together they determine it. Faithfulness fails while minimality holds.

The paper shows that this is not an isolated curiosity. It can happen in a whole family of mechanisms, and it makes standard methods miss true causes even when the sources, taken together, carry plenty of information.

To see where the information is, we ask the same question at two extremes:

| Question | Quantity | Related to |
|---|---|---|
| What does each source say about Y **on its own**? | F, the sum of I(Xᵢ; Y) | faithfulness |
| What does each source add **once all the others are known**? | M, the sum of I(Xᵢ; Y \| all the others) | minimality |

Their difference is **Ω_D = F − M**. A negative value means that information appears mostly when sources are combined (synergy). A positive value means that the sources mostly repeat one another (redundancy). Everything is measured in bits.

## Reproduce the paper

### Step 1. Install

You need Python 3.12. From the main folder of the repository:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/requirements.txt
```

On Windows, the second line is `.venv\Scripts\activate`. The versions are pinned because other versions of causal-learn or tigramite may give slightly different results in steps 3 and 4.

All experiments are in one file, `paper/experiments.py`, with one class for each. You choose which one to run by its name:

| Command | Class | What it answers | Time |
|---|---|---|---|
| `python paper/experiments.py profiles` | `ConditioningProfiles` | Where is the information? | seconds |
| `python paper/experiments.py matched` | `MatchedInformation` | Is a weak signal to blame? | minutes |
| `python paper/experiments.py searches` | `CausalSearches` | What do three methods find? | the longest |
| `python paper/experiments.py geometry` | `OmegaGeometry` | How does Ω_D behave? | seconds |

Your results go to `paper/output/`. The published ones stay untouched in `paper/results/`. At the end, each of the first three prints the **largest difference from the published table**. It should be zero, or a rounding error such as `6.5e-16`.

### Step 2. Where is the information?

```bash
python paper/experiments.py profiles
```

Start here. There is no sampling: every probability is computed exactly. We look at larger and larger groups of sources and ask how much they reveal about Y. You get two figures and two tables:

- `cmi_profiles_causal.csv`: the curves in the figures. For one interaction of order k, the information stays at zero until the whole group of k − 1 sources is included.
- `minimality_margin.csv`: the smallest contribution of any true cause. It is always positive, so minimality holds, but it can be very small.

### Step 3. Is a weak signal to blame?

```bash
python paper/experiments.py matched
```

This is the comparison that opens the paper. In each of 200 trials, a pairwise mechanism (k = 2) and a higher-order one (k = 3) carry **the same** total information about Y. The PC algorithm then looks for the true causes in 5000 samples of each.

You should get these fractions of causes found, saved trial by trial in `matched_signal_pc.csv`:

| Test level | Pairwise, k = 2 | Higher order, k = 3 |
|---|---|---|
| 0.05 | 0.861 | 0.058 |
| 0.01 | 0.829 | 0.010 |

The total information is the same, so a weak total signal cannot explain the gap.

### Step 4. What do three methods find?

```bash
python paper/experiments.py searches --workers 4
```

PC, GES and PCMCI look for the causes in mechanisms of order k = 2, 3, 4 and 5, with 500 to 5000 samples and 200 trials each. Use as many workers as you have free processor cores. With one worker it can take 20 minutes or more.

For k = 2, all three improve as the sample grows. For k = 3 and 5, PC and GES stay close to zero. PCMCI does a little better at k = 3, because a source that passes its first test by chance can reveal the others. The averages are in `baselines_causal_200trials.csv`.

**Short of time?** Add `--trials 5` in step 3 or 4. This checks that everything runs, but the averages will be noisy and are not compared with the published ones.

### Reading the tables

| Column | Meaning |
|---|---|
| `k` | interaction order, counting the target: k = 2 is pairwise |
| `N` | number of samples |
| `alpha` | level of the statistical test (GES does not use one) |
| `mean_recall` | average fraction of true causes found |
| `ci95_low`, `ci95_high` | 95% interval of that average |
| `k2_...`, `k3_...` | the same quantity in the pairwise and in the higher-order mechanism |
| `total_mi` | information about Y in all sources together |
| `full_parent_cmi` | information a source adds once all the others are known |

## Use the library

The library needs Python 3.9 or later and NumPy:

```bash
python -m pip install -e .
```

There are only two classes to learn: `Generators` creates a mechanism and `Measures` measures it.

```python
from causal_dynamics import Generators, Measures

# 1. A mechanism: Y is the parity of three fair bits, flipped 10% of the time
model = Generators.discrete("parity", n_sources=3, noise=0.1)

# 2. Data: 1000 observations, with columns X1, X2, X3, Y
rows = model.sample(1000, seed=7)

# 3. Information, from the exact probabilities and not from the samples
measures = Measures(model.population())
print(measures.faithfulness())   # F: about 0
print(measures.minimality())     # M: about 1.59
print(measures.omega_d())        # F - M: about -1.59
```

The result is negative, as expected: in a parity, each source is silent on its own.

**Choose a mechanism**

| Call | What it creates |
|---|---|
| `Generators.discrete(rule)` | no time; the rule is `parity`, `majority`, `additive`, `product` or `mixed` |
| `Generators.temporal(name)` | a process that evolves in time, such as `kinetic_product` or `sis_simplicial` |
| `Generators.gibbs(n, k, couplings)` | the family of the paper: n sources and one interaction order k |

The first two have `sample()`, `population()` (exact probabilities) and `ground_truth()` (the true causes). A `gibbs` model has `sample()` and `law()`, its exact probabilities. The remaining methods of `Generators` create the specific mechanisms used in the figures of the paper.

**Choose a measure**

| Call | What it tells you |
|---|---|
| `total()` | information about Y in all sources together |
| `conditional(i, given)` | what source i says about Y once the sources in `given` are known |
| `faithfulness()`, `minimality()` | F and M |
| `omega_d()` | F − M |
| `margin()` | smallest contribution of a single source |
| `profile()` | the curve of step 2 |

Sources are counted from zero, so X1 is source 0.

**Example with the family of the paper**

```python
from causal_dynamics import Generators, Measures

# Three sources and order k = 3: one coupling for each pair of sources
model = Generators.gibbs(n=3, k=3, couplings=[0.2, -0.1, 0.15])
measures = Measures(model.law())
print(measures.faithfulness())   # 0: no source is visible on its own
print(measures.margin() > 0)     # True: yet all of them are needed
```

The [documentation website](https://martinellitiago.github.io/causal-information-benchmark/) explains every [discrete](https://martinellitiago.github.io/causal-information-benchmark/discrete.html) and [temporal](https://martinellitiago.github.io/causal-information-benchmark/temporal.html) mechanism, with equations, and has the full [API](https://martinellitiago.github.io/causal-information-benchmark/api.html). The current version covers discrete variables and does not estimate information from samples.

## Seeing Omega_D

![Six surfaces: Omega_D and an all-depth contrast for copy, additive and parity dominated mixtures.](docs/source/_static/omega-mixture-regions.png)

Here we mix three mechanisms with three sources each:

- **Copy:** all sources are equal and Y repeats them, so they are redundant.
- **Additive:** each source pushes Y a little, independently.
- **Parity:** only the three sources together say something about Y, so they are synergistic.

**How to read it.** Each column is dominated by one mechanism (at least 60% of the mixture). Each point on the floor is one recipe for the mixture, and the height is the contrast in bits: red is positive, blue is negative. All panels share the same scales.

- **Top row:** Ω_D, the balance used in the paper. It compares only the two extremes, each source alone and each source given all the others.
- **Bottom row:** an exploratory contrast, Δ_all = I(X; Y) − M, which gives equal weight to every level in between. It is not used in the paper.

Q marks the point of each region where the two rows differ most:

| Region | Mixture at Q | Ω_D | Δ_all |
|:--|:--|--:|--:|
| Copy | 100% copy | +2.15 | +0.74 |
| Additive | 40% copy, 60% additive | +0.35 | +0.14 |
| Parity | 100% parity | −2.27 | −1.52 |

Redundancy pushes the balance up and synergy pushes it down. Two cautions: the sign of a sum does not prove that faithfulness or minimality holds for each source, and the three mechanisms include 8% of uniform noise so that every state is possible.

To draw the figure yourself, with the environment of step 1:

```bash
python paper/experiments.py geometry
```

## Cite and reuse

If this helps your work, please cite the [paper](https://arxiv.org/abs/2203.10665) and, for the code, the [citation file](CITATION.cff). The code is under the [MIT license](LICENSE).
