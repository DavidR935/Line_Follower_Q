"""Draws what the robot sees. Usage: python stage3.py [point] [seed]

`point` goes from 0 to 299 and says where on the track the robot is.
The three panels show the same place with the robot 2.5 cm to the left of
the tape, centered on it, and 2.5 cm to the right.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from robot import WHEEL_BASE
from sensors import read_sensors, sensor_positions, situation
from stage1 import tape_edges
from track import make_line

ON = "#d1450c"
OFF = "#8c8878"
SHIFTS = [(-2.5, "2.5 cm to the left"), (0.0, "centered"), (2.5, "2.5 cm to the right")]


def draw_view(ax, line, x, y, angle):
    """Close-up of the robot, the tape and the 5 sensors."""
    inner, outer = tape_edges(line)
    ax.fill(*outer.T, color="#1c1c1c")
    ax.fill(*inner.T, color="white")

    radius = WHEEL_BASE / 2
    ax.add_patch(plt.Circle((x, y), radius, fill=False, color="#2a6fb0", linewidth=1.5))
    ax.plot([x, x + radius * np.cos(angle)], [y, y + radius * np.sin(angle)], color="#2a6fb0", linewidth=1.5)

    points = sensor_positions(x, y, angle)
    readings = read_sensors(x, y, angle, line)
    ax.plot(*points.T, color="#2a6fb0", linewidth=1)
    for point, reading in zip(points, readings):
        ax.plot(*point, "o", markersize=9, color=ON if reading else OFF, markeredgecolor="white")

    ax.set_xlim(x - 12, x + 12)
    ax.set_ylim(y - 12, y + 12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return readings


if __name__ == "__main__":
    point = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    line = make_line(np.random.default_rng(seed))
    i = point % len(line)
    x, y = line[i]
    dx, dy = line[(i + 1) % len(line)] - line[i]
    angle = np.arctan2(dy, dx)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, (shift, name) in zip(axes, SHIFTS):
        # Move the robot sideways: positive is to its right.
        rx = x + shift * np.sin(angle)
        ry = y - shift * np.cos(angle)
        readings = draw_view(ax, line, rx, ry, angle)
        text = "".join(str(r) for r in readings)
        ax.set_title(f"Robot {name}\nsees {text}  ->  situation {situation(readings)}")
        print(f"{name:>20}: {text} -> situation {situation(readings)}")
    fig.suptitle(f"What the robot sees at point {point} (orange = sensor on the tape)")

    output = Path(__file__).parent / "outputs" / "stage3.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
