"""All numerical experiments of the paper, one class per experiment.

    python paper/experiments.py profiles     ConditioningProfiles   (seconds)
    python paper/experiments.py matched      MatchedInformation     (minutes)
    python paper/experiments.py searches     CausalSearches         (longest)
    python paper/experiments.py geometry     OmegaGeometry          (seconds)

Results are saved in paper/output. The published ones stay in paper/results.

The mechanisms come from ``Generators`` and the information quantities from
``Measures``, both in the folder causal_dynamics.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_dynamics import Generators, Measures  # noqa: E402

PUBLISHED = Path(__file__).resolve().parent / "results"
OUTPUT = Path(__file__).resolve().parent / "output"
SEED = 20260818
TEST_LEVELS = (0.05, 0.01)


class Search:
    """The three causal-discovery methods, with tests suited to binary data.

    Each method returns the fraction of true parents of Y that it finds. Every
    source is a true parent, and Y is the last column.
    """

    @staticmethod
    def _binary(data: np.ndarray) -> np.ndarray:
        return ((data + 1.0) / 2.0).astype(int)

    @staticmethod
    def _recall(graph: np.ndarray) -> float:
        y = len(graph) - 1
        return sum(graph[j, y] != 0 or graph[y, j] != 0 for j in range(y)) / y

    @classmethod
    def pc(cls, data: np.ndarray, alpha: float) -> float:
        from causallearn.search.ConstraintBased.PC import pc
        result = pc(cls._binary(data), alpha=alpha, indep_test="gsq", show_progress=False)
        return cls._recall(result.G.graph)

    @classmethod
    def ges(cls, data: np.ndarray) -> float:
        from causallearn.search.ScoreBased.GES import ges
        result = ges(cls._binary(data), score_func="local_score_BDeu")
        return cls._recall(result["G"].graph)

    @classmethod
    def pcmci(cls, series: np.ndarray, alpha: float) -> float:
        from tigramite import data_processing
        from tigramite.independence_tests.gsquared import Gsquared
        from tigramite.pcmci import PCMCI
        search = PCMCI(dataframe=data_processing.DataFrame(cls._binary(series)),
                       cond_ind_test=Gsquared(n_symbs=2), verbosity=0)
        p_values = search.run_pcmci(tau_max=1, pc_alpha=alpha)["p_matrix"]
        y = series.shape[1] - 1
        return sum(p_values[j, y, 1] < alpha for j in range(y)) / y


# =============================================================================
# Helpers shared by the experiments
# =============================================================================

def random_stream(*key: int) -> np.random.Generator:
    """Random generator identified by the experiment, the trial and its purpose."""
    return np.random.default_rng(np.random.SeedSequence([SEED, *key]))


def random_seed(*key: int) -> int:
    return int(np.random.SeedSequence([SEED, *key]).generate_state(1)[0])


def bootstrap_interval(values, seed: int, resamples: int = 5000) -> tuple[float, float]:
    """95% percentile interval of a mean, resampling whole trials."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    return tuple(float(q) for q in np.quantile(values[picks].mean(axis=1), (0.025, 0.975)))


def save_and_compare(name: str, rows: list[dict]) -> None:
    """Write a table and report how far it is from the published one."""
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def read(path):
        with path.open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def number(text):
        try:
            return float(text)
        except ValueError:
            return None

    new, published = read(OUTPUT / name), read(PUBLISHED / name)
    print(f"\nSaved paper/output/{name}")
    if len(new) != len(published):
        print("Short run: not compared with the published table.")
        return
    gaps = [abs(number(a[key]) - number(b[key])) for a, b in zip(new, published)
            for key in a if number(a[key]) is not None]
    print(f"Largest difference from the published table: {max(gaps):.1e}")


# =============================================================================
# Experiments
# =============================================================================

class ConditioningProfiles:
    """How much do the sources reveal as larger groups of them are considered?

    Exact enumeration, averaged over 40 coupling draws, for three kinds of model:
    one isolated interaction of order k among 4 sources; three separate blocks
    (k = 3, 4, 5) among 9 sources; and 9 correlated sources with a linear field.
    """

    DRAWS = 40
    STYLE = {
        "font.family": "serif",
        "font.serif": ["Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Palatino Linotype",
        "mathtext.it": "Palatino Linotype:italic",
        "mathtext.bf": "Palatino Linotype:bold",
        "axes.unicode_minus": False,
    }

    def summarise(self, model, rng, parents) -> dict:
        profiles, normalized, margins = [], [], []
        for _ in range(self.DRAWS):
            info = Measures(model(rng))
            profile = info.profile()
            profiles.append(profile)
            normalized.append(profile / info.total())
            margins.append(info.margin(parents))
        return {
            "raw_mean": np.mean(profiles, axis=0), "raw_std": np.std(profiles, axis=0),
            "mean": np.mean(normalized, axis=0), "std": np.std(normalized, axis=0),
            "margins": margins,
        }

    def run(self) -> None:
        rng = np.random.default_rng(SEED)
        results = {
            f"pure k={k}": self.summarise(lambda r, k=k: Generators.isolated_interaction(k, r), rng, range(k - 1))
            for k in (2, 3, 4, 5)
        }
        for name, model in (("sparse exclusive k=3,4,5", Generators.separate_blocks),
                            ("pairwise correlated-copy", Generators.correlated_sources)):
            results[name] = self.summarise(model, np.random.default_rng(SEED), range(9))

        save_and_compare("cmi_profiles_causal.csv", [
            {"family": name, "source_set_size": size + 1,
             "mean_M_bits": f"{r['raw_mean'][size]:.10g}",
             "std_M_bits": f"{r['raw_std'][size]:.10g}",
             "mean_M_over_total_mi": f"{r['mean'][size]:.10g}",
             "std_M_over_total_mi": f"{r['std'][size]:.10g}"}
            for name, r in results.items() for size in range(len(r["mean"]))])
        save_and_compare("minimality_margin.csv", [
            {"family": name, "mean_bits": f"{np.mean(r['margins']):.10g}",
             "std_bits": f"{np.std(r['margins']):.10g}",
             "smallest_draw_bits": f"{np.min(r['margins']):.10g}"}
            for name, r in results.items()])
        with plt.rc_context(self.STYLE):
            self.draw_isolated(results)
            self.draw_opposite(results)
        print("Figures saved in paper/output")

    def draw_isolated(self, results):
        """One panel per interaction order k."""
        manuscript_red = "#D0021B"
        spans = np.arange(4) + 2
        panel_limits = {2: 1.10, 3: 2.20, 4: 3.30, 5: 4.40}

        fig, axes = plt.subplots(2, 2, figsize=(3.35, 2.55))
        for panel, (axis, k) in enumerate(zip(axes.ravel(), (2, 3, 4, 5))):
            normalized_mean = results[f"pure k={k}"]["mean"]
            normalized_std = results[f"pure k={k}"]["std"]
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
        fig.savefig(OUTPUT / "pure_cmi_orders.pdf", bbox_inches="tight")
    def draw_opposite(self, results):
        """Plot separate synergy- and redundancy-dominant CMI trajectories."""
        manuscript_red = "#D0021B"
        profile_sizes = np.arange(9) + 2
        synergy_mean = results["sparse exclusive k=3,4,5"]["mean"]
        synergy_std = results["sparse exclusive k=3,4,5"]["std"]
        redundancy_mean = results["pairwise correlated-copy"]["mean"]
        redundancy_std = results["pairwise correlated-copy"]["std"]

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
        fig.savefig(OUTPUT / "mechanism_profiles_causal.pdf", bbox_inches="tight")

class MatchedInformation:
    """Does PC fail only because the total signal is weak?

    Each trial pairs a k = 3 model with a k = 2 model rescaled until both carry
    the same total information about Y. PC then runs on samples of both.
    """

    N_SOURCES, N_SAMPLES = 4, 5000

    def __init__(self, trials: int = 200):
        self.trials = trials

    def match(self, total: float, direction: np.ndarray) -> np.ndarray:
        """Rescale pairwise couplings, by bisection, to reach the given total."""
        def reaches(scale):
            model = Generators.gibbs(self.N_SOURCES, 2, scale * direction)
            return Measures(model.law()).total() >= total
        low, high = 0.0, 1.0
        while not reaches(high):
            high *= 2.0
            if high > 64.0:
                raise ValueError("Could not match the total information")
        for _ in range(45):
            middle = (low + high) / 2.0
            low, high = (low, middle) if reaches(middle) else (middle, high)
        return ((low + high) / 2.0) * direction

    def run(self) -> None:
        rows = []
        for trial in tqdm(range(self.trials), desc="matched trials"):
            j3 = random_stream(3, trial, 0).uniform(-1, 1, 6) * Generators.SCALE
            higher = Generators.gibbs(self.N_SOURCES, 3, j3)
            direction = random_stream(3, trial, 5).uniform(-1, 1, self.N_SOURCES)
            pairwise = Generators.gibbs(self.N_SOURCES, 2,
                                  self.match(Measures(higher.law()).total(), direction))
            seed = random_seed(3, self.N_SAMPLES, trial, 1)
            info = {"k3": Measures(higher.law()), "k2": Measures(pairwise.law())}
            data = {"k3": higher.sample(self.N_SAMPLES, seed),
                    "k2": pairwise.sample(self.N_SAMPLES, seed)}
            sources = range(self.N_SOURCES)
            for alpha in TEST_LEVELS:
                row = {"trial": trial, "N": self.N_SAMPLES, "alpha": alpha}
                for k, x in info.items():
                    row[f"{k}_total_mi"] = x.total()
                for k, x in info.items():
                    row[f"{k}_mean_marginal_mi"] = float(np.mean([x.conditional(i) for i in sources]))
                for k, x in info.items():
                    row[f"{k}_min_full_parent_cmi"] = x.margin()
                for k, x in data.items():
                    row[f"{k}_pc_recall"] = Search.pc(x, alpha)
                row["paired_recall_difference"] = row["k2_pc_recall"] - row["k3_pc_recall"]
                rows.append(row)
        save_and_compare("matched_signal_pc.csv", rows)
        print("\nFraction of true causes found by PC")
        for alpha in TEST_LEVELS:
            chosen = [r for r in rows if r["alpha"] == alpha]
            k2, k3, gap = (np.mean([r[key] for r in chosen]) for key in
                           ("k2_pc_recall", "k3_pc_recall", "paired_recall_difference"))
            low, high = bootstrap_interval([r["paired_recall_difference"] for r in chosen],
                                           SEED + int(100 * alpha))
            print(f"  test level {alpha}: k=2 {k2:.3f}   k=3 {k3:.3f}   "
                  f"difference {gap:.3f} (95% interval {low:.3f} to {high:.3f})")


class CausalSearches:
    """How many true causes do PC, GES and PCMCI find at each order k?"""

    N_SOURCES = 4
    ORDERS = (2, 3, 4, 5)
    SAMPLE_SIZES = (500, 1000, 2000, 5000)

    def __init__(self, trials: int = 200, workers: int = 1):
        self.trials, self.workers = trials, workers

    def condition(self, setting: tuple[int, int]) -> list[dict]:
        """All trials for one order k and one sample size N."""
        k, size = setting
        found = {("GES", None): []}
        found.update({(m, a): [] for a in TEST_LEVELS for m in ("PC", "PCMCI")})
        for trial in range(self.trials):
            count = math.comb(self.N_SOURCES, k - 1)
            couplings = random_stream(k, trial, 0).uniform(-1, 1, count) * Generators.SCALE
            model = Generators.gibbs(self.N_SOURCES, k, couplings)
            rows = model.sample(size, random_seed(k, size, trial, 1))
            series = model.sample_in_time(size, random_seed(k, size, trial, 2))
            found["GES", None].append(Search.ges(rows))
            for alpha in TEST_LEVELS:
                found["PC", alpha].append(Search.pc(rows, alpha))
                found["PCMCI", alpha].append(Search.pcmci(series, alpha))
        table = []
        for alpha in TEST_LEVELS:
            for method in ("PC", "GES", "PCMCI"):
                values = found[method, None if method == "GES" else alpha]
                code = 0 if method == "GES" else int(round(alpha * 1000))
                low, high = bootstrap_interval(values, random_seed(k, size, code, len(method)))
                table.append({"k": k, "N": size, "alpha": alpha, "algorithm": method,
                              "mean_recall": float(np.mean(values)), "ci95_low": low,
                              "ci95_high": high, "valid_trials": len(values)})
        return table

    def run(self) -> None:
        settings = list(itertools.product(self.ORDERS, self.SAMPLE_SIZES))
        with ProcessPoolExecutor(self.workers) as pool:
            parts = list(tqdm(pool.map(self.condition, settings),
                              total=len(settings), desc="conditions"))
        rows = [row for part in parts for row in part]
        save_and_compare("baselines_causal_200trials.csv", rows)
        print("\nFraction of true causes found, test level 0.05\n   k     N     PC    GES  PCMCI")
        for part in parts:
            values = "  ".join(f"{row['mean_recall']:.3f}" for row in part[:3])
            print(f"   {part[0]['k']}  {part[0]['N']:>4}  {values}")


class OmegaGeometry:
    """The figure of the README: two contrasts over mixtures of three mechanisms.

    Copy, parity and additive laws are mixed with weights that sum to one. Each
    point is one law and the height is a contrast in bits. This illustrates the
    formulas; it is not a causal-discovery experiment.
    """

    INK, GRAY, LIMIT = "#172f43", "#526675", 2.4
    STYLE = {'font.family':'DejaVu Sans', 'font.size':12,
        'text.color':"#172f43", 'axes.labelcolor':"#526675", 'xtick.color':"#526675",
        'ytick.color':"#526675", 'figure.facecolor':"#fffefb", 'axes.facecolor':"#fffefb",
        'savefig.facecolor':"#fffefb", 'axes.spines.top':False,
        'axes.spines.right':False, 'pdf.fonttype':42}

    def contrasts(self, *weights) -> tuple[float, float]:
        """Omega_D = F - M, and the exploratory all-depth contrast I(X;Y) - M."""
        measures = Measures(Generators.mixture(*weights))
        return measures.omega_d(), measures.total() - measures.minimality()

    def run(self) -> None:
        with plt.rc_context(self.STYLE):
            records = self.draw()
        for row in records:
            w, (omega, all_depths) = row["weights"], row["contrasts"]
            print(f"{row['region']}: Q = {w[0]:.0%} copy, {w[1]:.0%} parity, {w[2]:.0%} additive; "
                  f"Omega_D = {omega:+.2f} bits, all-depth contrast = {all_depths:+.2f} bits")
        print("Figure saved in paper/output/omega-mixture-regions.png")

    def draw(self):
        # Each region is a full triangular patch with dominant anchor weight >= 0.60.
        # No rescaling of the probabilities or contrasts is introduced.
        specs=[('Copy-dominated',0),('Additive-dominated',2),('Parity-dominated',1)]
        fig=plt.figure(figsize=(17,10))
        fig.text(.035,.965,'How the mixture changes the contrast',fontsize=25,weight='bold')
        fig.text(.035,.925,'Three probability regions • dominant anchor weight ≥ 60% • identical color and height scales',fontsize=13,color=self.GRAY)
        records=[]
        for col,(title,anchor) in enumerate(specs):
            points=[]
            for i in range(31):
                for j in range(31-i):
                    w=[.4*i/30,.4*j/30,.4*(30-i-j)/30]
                    w[anchor]+=.6
                    points.append((w,self.contrasts(*w)))
            q=max(points,key=lambda item:abs(item[1][0]-item[1][1]))
            w,d=q
            records.append({'region':title,'weights':w,'contrasts':d})
            fig.text(.035+col*.325,.877,title,fontsize=17,weight='bold')
            fig.text(.035+col*.325,.846,f'Q: Copy {w[0]:.0%} / Parity {w[1]:.0%} / Additive {w[2]:.0%}',fontsize=10.5,color=self.GRAY)
            r=np.array([v[0][0] for v in points]);s=np.array([v[0][1] for v in points])
            tri=mtri.Triangulation(r,s)
            for row in range(2):
                ax=fig.add_axes([.008+col*.325,.465-row*.39,.32,.355],projection='3d',computed_zorder=False)
                z=np.array([v[1][row] for v in points])
                val=d[row]
                surf=ax.plot_trisurf(tri,z,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-self.LIMIT,vcenter=0,vmax=self.LIMIT),shade=False,linewidth=0,zorder=1)
                if min(z)<0<max(z):
                    ax.tricontour(tri,z,levels=[0],colors=[self.INK],linewidths=1.7,zorder=2)
                ax.scatter([w[0]],[w[1]],[val],c=self.INK,s=65,edgecolors='white',depthshade=False,zorder=20)
                ax.text(w[0],w[1],val+.40,'Q',fontsize=14,weight='bold',zorder=21)
                label='ΩD' if row==0 else 'Δall'
                ax.set_title(f'{label}(Q) = {val:+.2f} bits',fontsize=15,pad=2,color=self.INK)
                ax.set(xlim=(min(r)-.015,max(r)+.015),ylim=(min(s)-.015,max(s)+.015),zlim=(-self.LIMIT,self.LIMIT))
                ax.set_xlabel('Copy weight',fontsize=10,labelpad=1);ax.set_ylabel('Parity weight',fontsize=10,labelpad=1)
                ax.set_xticks([min(r),max(r)]);ax.set_yticks([min(s),max(s)]);ax.set_zticks([-2,0,2])
                ax.tick_params(labelsize=9,pad=0)
                if col==0: ax.set_zlabel('bits',fontsize=10,labelpad=1)
                # One common camera for every patch and metric.
                ax.view_init(elev=16,azim=-25);ax.set_proj_type('ortho');ax.set_box_aspect((1,1,.8))
                for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                    axis.pane.fill=False;axis._axinfo['grid']['color']='#dbe2e5'
        cax=fig.add_axes([.28,.033,.44,.015])
        cb=fig.colorbar(surf,cax=cax,orientation='horizontal',ticks=[-2,-1,0,1,2]);cb.outline.set_visible(False)
        fig.savefig(OUTPUT / 'omega-mixture-regions.png',dpi=180,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)
        return records

def main() -> None:
    parser = argparse.ArgumentParser(description="Experiments of the paper.")
    commands = parser.add_subparsers(dest="experiment", required=True)
    commands.add_parser("profiles", help="conditioning profiles and minimality margins")
    matched = commands.add_parser("matched", help="PC with the total information matched")
    searches = commands.add_parser("searches", help="PC, GES and PCMCI")
    commands.add_parser("geometry", help="the Omega_D figure of the README")
    for command in (matched, searches):
        command.add_argument("--trials", type=int, default=200)
    searches.add_argument("--workers", type=int, default=1)
    options = vars(parser.parse_args())
    experiment = {"profiles": ConditioningProfiles, "matched": MatchedInformation,
                  "searches": CausalSearches, "geometry": OmegaGeometry}[options.pop("experiment")]
    OUTPUT.mkdir(exist_ok=True)
    experiment(**options).run()


if __name__ == "__main__":
    main()
