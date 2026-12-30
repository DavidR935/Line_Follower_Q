"""Builds a 3D scene of the robot on the hard track. Usage: python view3d.py [seed]

Trains the same two robots as `showcase.py` (without and with the bonus for
going straight), records one lap of each on the hard track and writes
outputs/robot3d.html. That page opens in a browser: the robot has the sizes
of the simulation and repeats the recorded lap, step by step.

The page loads the 3D library three.js from the internet, so it needs a
connection the first time it is opened.
"""

import json
import sys
from pathlib import Path

import numpy as np

from attempt import ACTIONS, STRAIGHT
from experiment import ATTEMPTS
from robot import DT, WHEEL_BASE
from sensors import SENSOR_AHEAD, SENSOR_OFFSETS, read_sensors, situation
from showcase import BONUS, hard_track, record_lap, tightest_curve
from stage1 import tape_edges
from track import LINE_HALF_WIDTH
from train import train, training_tracks

HERE = Path(__file__).parent


def lap_for_the_page(table, track):
    """One recorded lap, as plain lists that the page can read.

    `poses` has the robot before every step and after the last one. For step
    i, `situations[i]` is what it sees at `poses[i]` and `actions[i]` is what
    it does there.
    """
    moments = record_lap(table, track)
    dx, dy = track[1] - track[0]
    poses = [(track[0][0], track[0][1], np.arctan2(dy, dx))] + [(x, y, angle) for x, y, angle, _, _ in moments]
    actions = [int(action) for _, _, _, action, _ in moments]
    situations = [int(situation(read_sensors(x, y, angle, track))) for x, y, angle in poses[:-1]]
    return {
        "poses": np.round(poses, 4).tolist(),
        "situations": situations,
        "actions": actions,
        "covered": [round(covered, 4) for _, _, _, _, covered in moments],
        "finished": moments[-1][4] >= 1.0,
        "straight": float(np.mean(np.array(actions) == STRAIGHT)),
        "table": np.round(table, 2).tolist(),
    }


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    track = hard_track()
    inner, outer = tape_edges(track)

    runs = []
    for bonus in (0.0, BONUS):
        print(f"Training a robot with bonus {bonus}, {ATTEMPTS[-1]} attempts...")
        table, _, _ = train(training_tracks(), ATTEMPTS[-1], np.random.default_rng(seed), straight_bonus=bonus)
        run = lap_for_the_page(table, track)
        run["bonus"] = bonus
        run["name"] = f"Bonus {bonus}" if bonus else "No bonus"
        runs.append(run)
        print(f"  lap of {len(run['actions']) * DT:.1f} s, straight in {run['straight']:.0%} of its steps")

    data = {
        "seed": seed,
        "dt": DT,
        "wheelBase": WHEEL_BASE,
        "sensorAhead": SENSOR_AHEAD,
        "sensorOffsets": SENSOR_OFFSETS.tolist(),
        "tapeHalfWidth": LINE_HALF_WIDTH,
        "wheelSpeeds": ACTIONS,
        "straight": STRAIGHT,
        "attempts": ATTEMPTS[-1],
        "tightest": tightest_curve(track),
        "usual": min(tightest_curve(line) for line in training_tracks()),
        "track": np.round(track, 3).tolist(),
        "inner": np.round(inner, 3).tolist(),
        "outer": np.round(outer, 3).tolist(),
        "runs": runs,
    }

    template = (HERE / "view3d_template.html").read_text(encoding="utf-8")
    output = HERE / "outputs" / "robot3d.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8", newline="\n")
    print(f"Scene saved to {output}")
    print("Open that file in a browser to see it.")
