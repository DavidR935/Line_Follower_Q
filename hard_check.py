"""Checks the hard track with many robots and many starts. Usage: python hard_check.py [robots]

The animation of `showcase.py` shows one robot of each kind on one lap. This
program repeats that lap with `robots` robots of each kind (default 10), each
from 8 starts: 4 points of the track, in both directions. It does the same on
an even tighter track, to see where the robots stop coping.

It prints, for each track and each kind of robot, how many laps were finished,
the lap times and the share of steps going straight.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from attempt import STRAIGHT
from experiment import ATTEMPTS
from robot import DT
from showcase import BONUS, hard_track, record_lap, tightest_curve
from train import train, training_tracks

# The track of the animation, and one with tighter curves.
TRACKS = {
    "the hard track": hard_track(),
    "a tighter track": hard_track(waves=(3, 5, 8), sizes=(10, 7, 4), seed=2),
}
STARTS = [(point, direction) for point in (0, 150, 300, 450) for direction in (1, -1)]


def one_robot(job):
    """Trains one robot and runs every lap. Returns {track name: [(finished, seconds, straight share), ...]}."""
    bonus, seed = job
    table, _, _ = train(training_tracks(), ATTEMPTS[-1], np.random.default_rng(seed), straight_bonus=bonus)
    laps = {}
    for name, track in TRACKS.items():
        laps[name] = []
        for point, direction in STARTS:
            moments = record_lap(table, track, start=point, direction=direction)
            finished = bool(moments) and moments[-1][4] >= 1.0
            straight = sum(m[3] == STRAIGHT for m in moments) / max(len(moments), 1)
            laps[name].append((finished, len(moments) * DT, straight))
    return laps


if __name__ == "__main__":
    n_robots = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [(bonus, seed) for bonus in (0.0, BONUS) for seed in range(n_robots)]
    print(f"Training {len(jobs)} robots, {ATTEMPTS[-1]} attempts each (this takes a minute)")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(one_robot, jobs))

    usual = [tightest_curve(line) for line in training_tracks()]
    print(f"Tightest curve of the tracks they trained on: {min(usual):.1f} to {max(usual):.1f} cm")
    for name, track in TRACKS.items():
        print(f"\nOn {name} (tightest curve {tightest_curve(track):.1f} cm), {len(STARTS)} starts per robot:")
        for bonus in (0.0, BONUS):
            laps = [lap for job, result in zip(jobs, results) if job[0] == bonus for lap in result[name]]
            done = [lap for lap in laps if lap[0]]
            line = f"  bonus {bonus}: {len(done)} of {len(laps)} laps finished"
            if done:
                times = [lap[1] for lap in done]
                shares = [lap[2] for lap in done]
                line += f", in {min(times):.1f} to {max(times):.1f} s, going straight in {min(shares):.0%} to {max(shares):.0%} of the steps"
            print(line)
