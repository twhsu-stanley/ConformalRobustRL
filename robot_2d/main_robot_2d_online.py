"""Run Algorithm 2 and its fixed-uncertainty baselines on a shared map schedule."""

import sys
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from online_map_experiment import run_map_experiment
from robot_2d.robot_2d_motion_mdp import Robot2DMotionMDP
from robot_2d.utils_2d import plot_robot_motion, sample_deviation_2d

METHOD_SETTINGS = {
    "proposed": (None, None, "Proposed"),
    "nominal": (0.0, 0.0, "Nominal"),
    "localized_R_C_contamination": (0.5, 1.5, "localized (R,C)-contamination (R=0.5, C=1.5)"),
    "R_contamination_0.5": (0.5, np.inf, "R-contamination (R=0.5)"),
}


if __name__ == "__main__":
    n_deployment_episodes = 100
    episodes_per_map = 5
    map_seed = 2028
    n_obstacles = (25, 40)
    horizon = 100
    lr_init = 1.0
    step_start_decay_lr = 14000
    epsilon_init = 0.1
    epsilon_lb = 0.1
    epsilon_decay_rate = 1.0
    convergence_tol = 1e-5
    max_training_episodes = 8000000
    check_every = 10
    accelerated = True
    R_hat_init = 0.1
    delta = 0.1
    delta_1 = None
    eta = 0.02
    calibration_window = 100
    quantile_max = 1.75
    pilot_episodes = 100
    calibration_scores = None
    save_plots = False
    R_star = 0.4
    C_star = 1.3
    verbose = True
    seeds = (
        23, 67, 87, 101, 922, 1009, 2027, 3037, 4049, 5051, 6067, 7079, 8089, 9091, 10093,
        690348616, 547308039, 1097415845, 1150698349, 707051028, 1268207249, 533746917, 16993843,
        924374285, 1826775318, 786791527, 111861325, 838881197, 1701004120, 1019140556,
    )
    first_trial = 1
    methods = tuple(METHOD_SETTINGS)

    mdp = Robot2DMotionMDP(
        x_max=10.0, y_max=10.0, grid_shape=(10, 10),
        start_cell=(1, 1), goal_cell=(7, 6),
        gamma=0.9, movement_reward=0.0, goal_reward=1.0,
    )
    if not np.isfinite(R_star) or not 0 < R_star < 1:
        raise ValueError("R_star must be in (0, 1) for the directional-noise experiment.")

    if not np.allclose(mdp.cell_widths, 1.0, rtol=0, atol=1e-12):
        raise ValueError("This directional-noise experiment requires unit grid cells.")
    min_radius = np.linalg.norm(mdp.cell_widths) / 2

    def make_noise_sampler():
        return partial(
            sample_deviation_2d, radius=C_star, R_star=R_star, min_radius=min_radius,
            peak_angles=2 * np.pi * np.arange(5) / 5,
        )

    results_dir = Path(__file__).resolve().parent / "saved_results"
    checkpoint_path = results_dir / "q_transformer/checkpoint"
    q_initializer = None
    if checkpoint_path is not None:
        import torch
        from q_transformer.model import QTransformerPredictor

        torch.set_num_threads(4)
        q_initializer = QTransformerPredictor(checkpoint_path)

    controller_options = {
        "horizon": horizon, "training_horizon": horizon,
        "max_training_episodes": max_training_episodes, "R_hat_init": R_hat_init,
        "convergence_tol": convergence_tol, "training_check_every": check_every,
        "lr_init": lr_init, "step_start_decay_lr": step_start_decay_lr,
        "epsilon_init": epsilon_init, "epsilon_lb": epsilon_lb,
        "epsilon_decay_rate": epsilon_decay_rate, "delta": delta, "delta_1": delta_1,
        "eta": eta, "quantile_max": quantile_max, "calibration_scores": calibration_scores,
        "calibration_window": calibration_window, "pilot_episodes": pilot_episodes,
        "q_initializer": q_initializer, "accelerated_training": accelerated,
    }
    run_map_experiment(
        mdp, n_episodes=n_deployment_episodes, episodes_per_map=episodes_per_map,
        map_seed=map_seed, n_obstacles=n_obstacles,
        seeds=seeds, first_trial=first_trial, methods=methods, method_settings=METHOD_SETTINGS,
        make_noise_sampler=make_noise_sampler,
        disturbance_settings={"R_star": R_star, "C_star": C_star, "min_radius": min_radius},
        controller_options=controller_options, output_dir=results_dir / "online/varying_maps",
        verbose=verbose, plot_final_policy=plot_robot_motion if save_plots else None,
    )
