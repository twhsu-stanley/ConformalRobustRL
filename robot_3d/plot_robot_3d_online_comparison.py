"""Plot saved 3D online results from the varying-map experiment."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from online_map_experiment import load_map_experiment, print_map_experiment_summary
from utils import plot_R, plot_acp, plot_R_acp, plot_performance
from utils import plot_acp_empirical_coverage, print_and_save_summary


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parent / "saved_results/online/varying_maps"
    experiment = load_map_experiment(output_dir)
    runs, method_labels = experiment["runs"], experiment["method_labels"]
    print_and_save_summary(
        output_dir / "online_summary.txt", print_map_experiment_summary, experiment,
    )
    episode_xlim = (0, max(len(run["history"]) for run in runs))
    r_estimation_runs = [run for run in runs if run["fixed_R"] is None]
    acp_runs = [run for run in runs if run["fixed_C"] is None]
    # Set limits here; for plot_acp, keys 0/1 select the scores/quantile and delta figures.
    figures = {
        "policy_comparison": plot_performance(runs, method_labels, xlim=episode_xlim, ylim=(0, 0.2))
    }
    if r_estimation_runs:
        figures["r_estimation"] = plot_R(r_estimation_runs, xlim=episode_xlim, ylim=(0, 0.6))
    if acp_runs:
        figures["acp_scores_quantile"], figures["acp_delta_k"] = plot_acp(
            acp_runs, xlim=episode_xlim, ylim=None,
        )
        figures["acp_empirical_converage"] = plot_acp_empirical_coverage(
            acp_runs, xlim=episode_xlim, ylim=(0, 1),
        )
    if r_estimation_runs and acp_runs:
        figures["r_acp"] = plot_R_acp(
            r_estimation_runs, acp_runs, xlim=episode_xlim, ylim={0: (0, 0.6), 1: (0, 1)},
        )
    for name, fig in figures.items():
        for axis in fig.axes:
            axis.grid(alpha=0.25, axis="y")
            if axis.get_legend_handles_labels()[0]:
                axis.legend()
        for extension in ("png", "pdf"):
            fig.savefig(output_dir / f"{name}.{extension}", dpi=180)
        plt.close(fig)
    print(f"Saved plots to {output_dir}")
