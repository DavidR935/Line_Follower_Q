"""Draws where the robot goes with different wheel speeds. Usage: python stage2.py

Every robot starts at the same place, pointing up, and keeps its two wheel
speeds fixed for 3 seconds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from robot import DT, WHEEL_BASE, move

# (left wheel, right wheel, color) in cm per second
CASES = [
    (20.0, 20.0, "#1c1c1c"),
    (12.0, 20.0, "#d1450c"),
    (20.0, 12.0, "#2a6fb0"),
    (4.0, 20.0, "#c98a00"),
    (-8.0, 8.0, "#7a7a7a"),
]
SECONDS = 3.0


def drive(left, right, seconds=SECONDS):
    """Path of a robot that keeps the same wheel speeds. Returns (xs, ys, angle)."""
    x, y, angle = 0.0, 0.0, np.pi / 2
    xs, ys = [x], [y]
    for _ in range(round(seconds / DT)):
        x, y, angle = move(x, y, angle, left, right)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys), angle


def draw_robot(ax, x, y, angle, color):
    """A circle the size of the robot and a short line showing where it points."""
    radius = WHEEL_BASE / 2
    ax.add_patch(plt.Circle((x, y), radius, fill=False, color=color, linewidth=1.5))
    ax.plot([x, x + radius * np.cos(angle)], [y, y + radius * np.sin(angle)], color=color, linewidth=1.5)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(8, 8))
    for left, right, color in CASES:
        xs, ys, angle = drive(left, right)
        ax.plot(xs, ys, color=color, linewidth=2, label=f"left {left:g}, right {right:g}")
        draw_robot(ax, xs[-1], ys[-1], angle, color)
    ax.plot(0, 0, "o", color="black", markersize=5)
    ax.set_aspect("equal")
    ax.set_xlabel("cm")
    ax.set_ylabel("cm")
    ax.legend(title="wheel speeds (cm/s)", loc="lower right")
    ax.set_title(f"Same start, {SECONDS:g} seconds, different wheel speeds")

    output = Path(__file__).parent / "outputs" / "stage2.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
