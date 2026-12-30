"""The robot before learning: it chooses at random. Usage: python stage4.py [seed]

Runs 200 attempts on 50 tracks with a robot that picks any of its 3 actions
at random. This is the starting point the trained robot is compared with.

Left: 8 of those attempts on one track. Right: how long each of the 200 lasted.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attempt import ACTIONS, MAX_STEPS, run_attempt, start_position
from stage1 import draw_track
from track import make_line

N_TRACKS = 50
ATTEMPTS_PER_TRACK = 4
COLORS = ["#d1450c", "#2a6fb0", "#c98a00", "#3b8f5a", "#7a4fb0", "#b0306a", "#1f8a8a", "#6b6b6b"]


def random_robot(rng):
    """A `choose` function that ignores the situation and picks any action."""
    return lambda situation_number: rng.integers(len(ACTIONS))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(seed)
    lines = [make_line(np.random.default_rng(2000 + i)) for i in range(N_TRACKS)]

    all_steps, all_totals = [], []
    for line in lines:
        for _ in range(ATTEMPTS_PER_TRACK):
            steps, total, _ = run_attempt(line, start_position(line, rng), random_robot(rng))
            all_steps.append(steps)
            all_totals.append(total)
    all_steps = np.array(all_steps)

    # 8 more attempts on the first track, only for the drawing.
    paths = [run_attempt(lines[0], start_position(lines[0], rng), random_robot(rng))[2] for _ in COLORS]

    print(f"Random robot, {len(all_steps)} attempts on {N_TRACKS} tracks")
    print(f"  steps before losing the line: {all_steps.mean():.1f} on average (max {all_steps.max()})")
    print(f"  reward per attempt: {np.mean(all_totals):.1f} on average")
    print(f"  attempts that reached {MAX_STEPS} steps: {(all_steps >= MAX_STEPS).sum()}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.5))
    draw_track(left, lines[0])
    for color, path in zip(COLORS, paths):
        xs, ys = np.array(path).T
        left.plot(xs, ys, color=color, linewidth=2)
        left.plot(xs[0], ys[0], "o", color=color, markersize=5)
        left.plot(xs[-1], ys[-1], "x", color=color, markersize=8)
    left.set_title("Random attempts on one track (dot = start, x = lost)")

    right.hist(all_steps, bins=30, color="#8c8878")
    right.axvline(all_steps.mean(), color="#d1450c", linewidth=2)
    right.set_xlabel("steps before losing the line")
    right.set_ylabel("attempts")
    right.set_title(f"Random robot: {all_steps.mean():.1f} steps on average")

    output = Path(__file__).parent / "outputs" / "stage4.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
