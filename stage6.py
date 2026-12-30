"""Trains the robot and measures it on tracks it never saw. Usage: python stage6.py [seeds]

`seeds` is how many times the whole training is repeated, each with its own
random numbers (default 5).

Left: the robot before learning. Middle: after training. Right: how many steps
it follows the line, measured after 0, 1, 2... attempts of training.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attempt import LOST_REWARD, MAX_STEPS, run_attempt, start_position
from qtable import best_action
from robot import DT
from stage1 import draw_track
from stage4 import random_robot
from train import N_ATTEMPTS, measure, train, training_tracks, unseen_tracks

CHECKPOINTS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
CURVE_TRACKS = 10  # unseen tracks used for each point of the curve
ORANGE = "#d1450c"
GRAY = "#8c8878"


def learning_curve(snapshots, lines):
    """Average steps of each saved table, on the same tracks and starts."""
    return [np.mean(measure(snapshots[c], lines, np.random.default_rng(99))[0]) for c in CHECKPOINTS]


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    train_lines = training_tracks()
    new_lines = unseen_tracks()

    # The starting point: a robot that chooses at random.
    rng = np.random.default_rng(0)
    random_steps = [run_attempt(line, start_position(line, rng), random_robot(rng))[0] for line in new_lines for _ in range(4)]

    print(f"Training {n_seeds} robots, {N_ATTEMPTS} attempts each, on {len(train_lines)} tracks")
    print(f"{'seed':>5}{'training steps':>16}{'robot time':>12}{'steps on new tracks':>21}{'completed':>11}{'centered':>10}")
    curves, tables = [], []
    for seed in range(n_seeds):
        table, history, snapshots = train(train_lines, N_ATTEMPTS, np.random.default_rng(seed), snapshot_at=CHECKPOINTS)
        snapshots[N_ATTEMPTS] = table
        curves.append(learning_curve(snapshots, new_lines[:CURVE_TRACKS]))
        tables.append(table)

        all_steps, all_totals = measure(table, new_lines, np.random.default_rng(99))
        completed = sum(steps >= MAX_STEPS for steps in all_steps)
        # Share of the steps with the tape under the middle sensor: the total
        # reward is one point per such step, minus the punishment if it got lost.
        points = sum(total - (LOST_REWARD if steps < MAX_STEPS else 0) for steps, total in zip(all_steps, all_totals))
        centered = points / sum(all_steps)
        seconds = sum(history) * DT
        print(f"{seed:>5}{sum(history):>16}{seconds:>10.0f} s{np.mean(all_steps):>21.1f}{completed:>8}/{len(new_lines)}{centered:>10.0%}")
    curves = np.array(curves)

    reached = sum(steps >= MAX_STEPS for steps in random_steps)
    print(f"\nRandom robot: {np.mean(random_steps):.1f} steps on average, on the same {len(new_lines)} tracks")
    print(f"Random robot: {reached} of {len(random_steps)} attempts reach the end")
    print("Average steps after each number of attempts:")
    for checkpoint, value in zip(CHECKPOINTS, curves.mean(axis=0)):
        print(f"  {checkpoint:>3} attempts: {value:6.1f}")

    # How much of the table the robot really uses, and its row for "tape in the middle".
    used = [int(np.any(table != 0, axis=1).sum()) for table in tables]
    left, straight, right = tables[0][4]
    print(f"\nRows of the table that changed, of {len(tables[0])}: {min(used)} to {max(used)} in each robot")
    print(f"First robot, row 4 (it sees 00100): left {left:.2f}, straight {straight:.2f}, right {right:.2f}")

    track = new_lines[0]
    fig, (before, after, curve) = plt.subplots(1, 3, figsize=(18, 6))

    draw_track(before, track)
    rng = np.random.default_rng(1)
    for _ in range(8):
        xs, ys = np.array(run_attempt(track, start_position(track, rng), random_robot(rng))[2]).T
        before.plot(xs, ys, color=GRAY, linewidth=2)
        before.plot(xs[-1], ys[-1], "x", color=GRAY, markersize=8)
    before.set_title(f"Before: random moves, {np.mean(random_steps):.0f} steps")

    draw_track(after, track)
    steps, _, path = run_attempt(track, start_position(track, np.random.default_rng(1)), lambda s: best_action(tables[0], s))
    xs, ys = np.array(path).T
    after.plot(xs, ys, color=ORANGE, linewidth=2.5)
    after.plot(xs[0], ys[0], "o", color=ORANGE, markersize=7)
    after.set_title(f"After {N_ATTEMPTS} attempts: {steps} steps on a track it never saw")

    for one in curves:
        curve.plot(CHECKPOINTS, one, color=ORANGE, linewidth=1, alpha=0.3)
    curve.plot(CHECKPOINTS, curves.mean(axis=0), "o-", color=ORANGE, linewidth=2.5)
    curve.axhline(np.mean(random_steps), color=GRAY, linestyle="--", linewidth=1)
    curve.text(N_ATTEMPTS, np.mean(random_steps) + 8, "random robot", color=GRAY, ha="right")
    curve.set_xlabel("attempts of training")
    curve.set_ylabel(f"steps following the line (max {MAX_STEPS})")
    curve.set_title(f"Measured on {CURVE_TRACKS} new tracks, average of {n_seeds} robots")
    curve.set_ylim(0, MAX_STEPS * 1.05)

    output = Path(__file__).parent / "outputs" / "stage6.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
