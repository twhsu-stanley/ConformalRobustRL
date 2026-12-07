"""Plot saved 2D online results from the varying-map experiment."""

import sys
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from online_map_experiment import load_map_experiment, print_map_experiment_summary
from robot_2d.utils_2d import plot_trajectories
from utils import plot_R, plot_acp, plot_R_acp, plot_performance
from utils import plot_acp_empirical_coverage, print_and_save_summary


if __name__ == "__main__":
    trajectory_map = 12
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
        "policy_comparison": plot_performance(runs, method_labels, xlim=episode_xlim, ylim=(0, 0.3))
    }
    if r_estimation_runs:
        figures["r_estimation"] = plot_R(r_estimation_runs, xlim=episode_xlim, ylim=(0, 1))
    if acp_runs:
        figures["acp_scores_quantile"], figures["acp_delta_k"] = plot_acp(
            acp_runs, xlim=episode_xlim, ylim=None,
        )
        figures["acp_empirical_converage"] = plot_acp_empirical_coverage(
            acp_runs, xlim=episode_xlim, ylim=(0, 1),
        )
    if r_estimation_runs and acp_runs:
        figures["r_acp"] = plot_R_acp(
            r_estimation_runs, acp_runs, xlim=episode_xlim, ylim={0: (0, 1), 1: (0, 1)},
        )
    for name, fig in figures.items():
        for axis in fig.axes:
            axis.grid(alpha=0.25, axis="y")
            if axis.get_legend_handles_labels()[0]:
                axis.legend()
        for extension in ("png", "pdf"):
            fig.savefig(output_dir / f"{name}.{extension}", dpi=180)
        plt.close(fig)
    trajectory_map = min(trajectory_map, len(experiment["maps"]))
    mdp = runs[0]["mdp"].clone(nominal=True)
    mdp.set_obstacles(experiment["maps"][trajectory_map - 1])
    for method, label in method_labels.items():
        method_runs = []
        for run in runs:
            if run["method"] == method:
                history = [row for row in run["history"] if row["map_index"] == trajectory_map]
                method_runs.append({**run, "mdp": mdp, "history": history})
        fig = plot_trajectories(method_runs, f"{label} (map {trajectory_map})")
        name = f"trajectories_{method}_map_{trajectory_map}"
        fixed_R, fixed_C = method_runs[0]["fixed_R"], method_runs[0]["fixed_C"]
        if method != "nominal" and fixed_R is not None and fixed_C is not None:
            radius = f"_C{fixed_C:g}" if isfinite(fixed_C) else ""
            name = f"trajectories_R_{fixed_R:g}{radius}_map{trajectory_map}"
        for extension in ("png", "pdf"):
            fig.savefig(output_dir / f"{name}.{extension}", dpi=180)
        plt.close(fig)
    print(f"Saved plots to {output_dir}")
