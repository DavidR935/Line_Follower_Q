"""Our own experiment: a bonus for going straight. Usage: python stage7.py [seeds]

Trains robots with each size of bonus and each length of training, `seeds`
robots of each kind (default 10), and measures them on the 50 unseen tracks.
The robots are trained at the same time, one per processor.

Left: what two robots do in their first steps, without and with the bonus.
Middle: how many robots learn to go straight. Right: how many tracks they
still follow to the end.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attempt import STRAIGHT, run_attempt, start_position
from experiment import ATTEMPTS, BONUSES, measure_straight
from qtable import best_action
from robot import DT
from train import train, training_tracks, unseen_tracks

EXAMPLE_BONUS = 0.2
SHOWN_STEPS = 120
ORANGE = "#d1450c"
BLUE = "#2a6f97"
GRAY = "#8c8878"
COLORS = {ATTEMPTS[0]: GRAY, ATTEMPTS[1]: ORANGE}


def one_robot(job):
    """Trains one robot and measures it. Returns (completed tracks, straight share)."""
    bonus, n_attempts, seed = job
    table, _, _ = train(training_tracks(), n_attempts, np.random.default_rng(seed), straight_bonus=bonus)
    return measure_straight(table, unseen_tracks(), np.random.default_rng(99))


def example(bonus):
    """One trained robot on one unseen track: its actions and its average speed."""
    table, _, _ = train(training_tracks(), ATTEMPTS[-1], np.random.default_rng(0), straight_bonus=bonus)
    track = unseen_tracks()[0]
    actions = []

    def choose(s):
        actions.append(best_action(table, s))
        return actions[-1]

    steps, _, path = run_attempt(track, start_position(track, np.random.default_rng(1)), choose)
    path = np.array(path)
    distance = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    return actions, distance / (steps * DT)


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_tracks = len(unseen_tracks())
    jobs = [(bonus, n_attempts, seed) for n_attempts in ATTEMPTS for bonus in BONUSES for seed in range(n_seeds)]
    print(f"Training {len(jobs)} robots...")
    with ProcessPoolExecutor() as pool:
        results = dict(zip(jobs, pool.map(one_robot, jobs)))

    learned, completed = {}, {}
    print(f"\n{'attempts':>9}{'bonus':>7}{'robots that go straight':>25}{'their straight steps':>22}{'tracks completed (worst, average)':>35}")
    for n_attempts in ATTEMPTS:
        for bonus in BONUSES:
            robots = [results[(bonus, n_attempts, seed)] for seed in range(n_seeds)]
            shares = [straight for _, straight in robots if straight > 0.5]
            done = [c for c, _ in robots]
            learned[(n_attempts, bonus)] = len(shares)
            completed[(n_attempts, bonus)] = done
            share = f"{np.mean(shares):.0%}" if shares else "-"
            print(f"{n_attempts:>9}{bonus:>7}{len(shares):>19} of {n_seeds}{share:>22}{min(done):>22}, {np.mean(done):.1f} of {n_tracks}")

    examples = {bonus: example(bonus) for bonus in (0.0, EXAMPLE_BONUS)}
    print(f"\nOne robot of each kind, {ATTEMPTS[-1]} attempts, on a track it never saw:")
    for bonus, (actions, speed) in examples.items():
        print(f"  bonus {bonus}: straight in {actions.count(STRAIGHT) / len(actions):.0%} of its steps, {speed:.1f} cm/s on average")

    fig = plt.figure(figsize=(18, 6))
    grid = fig.add_gridspec(2, 3)
    x = np.arange(len(BONUSES))
    width = 0.38

    for row, (bonus, (actions, speed)) in enumerate(examples.items()):
        ax = fig.add_subplot(grid[row, 0])
        ax.step(range(SHOWN_STEPS), actions[:SHOWN_STEPS], where="post", color=BLUE if bonus else GRAY, linewidth=1.5)
        ax.set_yticks([0, 1, 2], ["left", "straight", "right"])
        ax.set_ylim(-0.3, 2.3)
        ax.set_title(f"{'Bonus ' + str(bonus) if bonus else 'No bonus'}: {speed:.1f} cm/s", fontsize=11)
        if row:
            ax.set_xlabel(f"first {SHOWN_STEPS} steps on a new track")

    bars = fig.add_subplot(grid[:, 1])
    for i, n_attempts in enumerate(ATTEMPTS):
        heights = [learned[(n_attempts, bonus)] for bonus in BONUSES]
        bars.bar(x + (i - 0.5) * width, heights, width, color=COLORS[n_attempts], label=f"{n_attempts} attempts")
    bars.set_xticks(x, [str(bonus) for bonus in BONUSES])
    bars.set_ylim(0, n_seeds * 1.15)
    bars.set_xlabel("bonus for going straight")
    bars.set_ylabel(f"robots, of {n_seeds}")
    bars.set_title("Robots that learn to go straight")
    bars.legend(loc="upper left")

    dots = fig.add_subplot(grid[:, 2])
    for i, n_attempts in enumerate(ATTEMPTS):
        for j, bonus in enumerate(BONUSES):
            done = completed[(n_attempts, bonus)]
            spread = np.linspace(-0.12, 0.12, len(done))
            dots.plot(j + (i - 0.5) * width + spread, done, "o", color=COLORS[n_attempts], alpha=0.6, markersize=5)
            dots.plot([j + (i - 0.5) * width - 0.16, j + (i - 0.5) * width + 0.16], [np.mean(done)] * 2, color=COLORS[n_attempts], linewidth=2.5)
    dots.set_xticks(x, [str(bonus) for bonus in BONUSES])
    dots.set_ylim(0, n_tracks * 1.05)
    dots.set_xlabel("bonus for going straight")
    dots.set_ylabel(f"tracks completed, of {n_tracks}")
    dots.set_title("New tracks each robot follows to the end (line: average)")

    fig.tight_layout()
    output = Path(__file__).parent / "outputs" / "stage7.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
