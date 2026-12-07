"""Run matched online trials on a shared schedule of generated obstacle maps."""

import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from conformally_robust_controller import ConformallyRobustController
from generate_grid_maps import training_maps
from q_transformer.data import format_prompt
from utils import print_and_save_summary, print_online_summary


RESULTS_FILENAME = "varying_maps_results.pkl"
LOCALIZED_METHOD = "localized_R_C_contamination"


def _sample_maps(mdp, n_maps, n_obstacles, map_seed):
    """Generate distinct layouts with the configured start and goal."""
    layouts = training_maps(
        mdp, n_maps, n_obstacles=n_obstacles, seed=map_seed,
        fixed_endpoints=True, require_clearance_detour=True,
    )
    maps = []
    for layout in layouts:
        occupied = np.argwhere(layout.obstacle_mask)
        maps.append(tuple(tuple(map(int, cell[::-1])) for cell in occupied))
    return maps


def _trial_disturbances(mdp, make_noise_sampler, trial_seed, horizon, n_episodes, pilot_episodes):
    """Collect pilot scores and sample one disturbance sequence in deployment-step order."""
    action_seed, pilot_seed, deployment_seed = np.random.SeedSequence(trial_seed).spawn(3)
    sampler = make_noise_sampler()
    pilot_scores = []
    if pilot_episodes:
        mdp.noise_sampler = sampler
        pilot_env = mdp.clone(max_episode_steps=horizon, seed=int(pilot_seed.generate_state(1)[0]))
        action_rng = np.random.default_rng(action_seed)

        def random_policy(_state):
            return int(action_rng.integers(pilot_env.action_space.n))

        for _ in range(pilot_episodes):
            pilot_scores.append(pilot_env.deploy_policy(random_policy)["score"])
    # The same sampler retains the angular state reached during the 2D pilot.
    rng = np.random.default_rng(deployment_seed)
    position = mdp.coordinates(mdp.start_state)
    disturbances = np.array([sampler(position, rng) for _ in range(n_episodes * horizon)])
    return pilot_scores, disturbances


def load_map_experiment(output_dir):
    with (Path(output_dir) / RESULTS_FILENAME).open("rb") as file:
        return pickle.load(file)


def map_performance(experiment, method):
    """Return each map's mean discounted return, goal rate, and collision rate."""
    histories = [run["history"] for run in experiment["runs"] if run["method"] == method]
    episodes = [row for history in histories for row in history]
    indices = np.asarray([row["map_index"] for row in episodes], dtype=int) - 1
    n_maps = len(experiment["maps"])
    counts = np.bincount(indices, minlength=n_maps)
    if np.any(counts == 0):
        raise ValueError(f"Missing deployment episodes for {method} on at least one map.")
    metrics = ("discounted_return", "goal_reached", "collision")
    averages = []
    for metric in metrics:
        values = [row[metric] for row in episodes]
        averages.append(np.bincount(indices, weights=values, minlength=n_maps) / counts)
    return np.column_stack(averages)


def print_map_experiment_summary(experiment):
    labels = experiment["method_labels"]
    print_online_summary(experiment["runs"], labels, maps=experiment["maps"],
                         episodes_per_map=experiment["episodes_per_map"])
    if "proposed" in labels and LOCALIZED_METHOD in labels:
        baseline = map_performance(experiment, LOCALIZED_METHOD)
        gains = map_performance(experiment, "proposed") - baseline
        print(f"Proposed vs. fixed (R,C) across {len(gains)} maps")
        print(f"{'Map':>4} {'Return gain':>12} {'Goal gain (pp)':>15} "
              f"{'Collision reduction (pp)':>25}")
        for index, (returns, goal, collision) in enumerate(gains, 1):
            print(f"{index:>4} {returns:>+12.4f} {100 * goal:>+15.1f} {-100 * collision:>+25.1f}")


def run_map_experiment(
    mdp, *, n_episodes, episodes_per_map, map_seed, n_obstacles, seeds, first_trial,
    methods, method_settings, make_noise_sampler, disturbance_settings, controller_options,
    output_dir, verbose=True, plot_final_policy=None,
):
    """Apply the same map order and per-trial noise sequence to every method."""
    for name, value in (("n_episodes", n_episodes), ("episodes_per_map", episodes_per_map)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    labels = {method: method_settings[method][2] for method in methods}
    n_maps = (n_episodes + episodes_per_map - 1) // episodes_per_map
    maps = _sample_maps(mdp, n_maps, n_obstacles, map_seed)
    mdp.set_obstacles(maps[0])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def setup_episode(controller, index):
        map_index, within_map = divmod(index, episodes_per_map)
        if index > 0 and within_map == 0:
            controller.training_env.set_obstacles(maps[map_index])
            controller.deployment_env.set_obstacles(maps[map_index])
        return {"map_index": map_index + 1}

    initial_scores = controller_options.get("calibration_scores")
    q_initializer = controller_options.get("q_initializer")
    warm_starts = {}

    def warm_start(training_env, R, C):
        # Identical BERT prompts give identical initial Q-tables. Each solve still copies its Q0.
        prompt = format_prompt(training_env, R, C)
        if prompt not in warm_starts:
            warm_starts[prompt] = q_initializer(training_env, R, C)
        return warm_starts[prompt]

    pilot_episodes = 0
    if initial_scores is None and any(method_settings[method][1] is None for method in methods):
        pilot_episodes = controller_options["pilot_episodes"]
    runs = []
    for trial, trial_seed in enumerate(seeds, first_trial):
        pilot_scores, disturbances = _trial_disturbances(
            mdp, make_noise_sampler, trial_seed, controller_options["horizon"], n_episodes,
            pilot_episodes,
        )
        scores = pilot_scores if initial_scores is None and pilot_scores else initial_scores
        for index, method in enumerate(methods):
            seed = trial_seed + 100000 * index
            if verbose:
                print(f"\nTrial {trial} (seed={trial_seed}), method={labels[method]}", flush=True)
            replay = iter(disturbances)

            def replay_disturbance(_position, _rng, iterator=replay):
                return next(iterator)

            mdp.noise_sampler = replay_disturbance
            fixed_R, fixed_C, _ = method_settings[method]
            options = dict(controller_options)
            options["calibration_scores"] = scores if fixed_C is None else None
            if q_initializer is not None:
                options["q_initializer"] = warm_start
            controller = ConformallyRobustController(
                mdp, seed=seed, R=fixed_R, C=fixed_C, episode_setup=setup_episode, **options,
            )
            controller.run(n_episodes, verbose=verbose)
            deployment_mdp = controller.deployment_env
            run = {
                "method": method, "seed": seed, "trial_seed": trial_seed, "trial": trial,
                "mdp": deployment_mdp.clone(nominal=True), "horizon": controller.horizon,
                "map_seed": map_seed, **disturbance_settings,
                "fixed_R": controller.fixed_R, "fixed_C": controller.fixed_C,
                "history": controller.history, "Q": controller.Q, "policy": controller.policy,
                "visit_counts": controller.agent.visit_counts,
            }
            if controller.fixed_R is None:
                run["final_R"] = controller.R_hat
            if controller.acp is not None:
                run.update({
                    "delta": controller.acp.delta, "delta_1": controller.acp.delta_1,
                    "eta": controller.acp.eta, "calibration_window": controller.acp.scores.maxlen,
                    "quantile_max": controller.acp.quantile_max, "pilot_scores": pilot_scores,
                    "initial_calibration_scores": controller.initial_calibration_scores,
                    "final_delta": controller.acp.delta_k,
                })
            runs.append(run)
            if plot_final_policy is not None:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                figure = plot_final_policy(
                    deployment_mdp, controller.Q, controller.policy,
                    controller.history[-1]["positions"], f"Final {method} policy",
                )
                figure.savefig(output_dir / f"final_policy_{method}_trial_{trial}.png", dpi=160)
                plt.close(figure)
    experiment = {"maps": maps, "episodes_per_map": episodes_per_map, "runs": runs,
                  "method_labels": labels}
    # Publish the complete batch and its map order together.
    temporary_file = NamedTemporaryFile(dir=output_dir, delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            pickle.dump(experiment, temporary_file)
        temporary_path.replace(output_dir / RESULTS_FILENAME)
    finally:
        temporary_path.unlink(missing_ok=True)
    print_and_save_summary(
        output_dir / "online_summary.txt", print_map_experiment_summary, experiment,
    )
    return experiment
