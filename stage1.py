"""Draws random tracks and checks `on_line` by eye. Usage: python stage1.py [seed]

Top row: 4 random tracks.
Bottom: a close-up of the first track with random points on it.
Orange points are the ones `on_line` says are on the tape.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from track import LINE_HALF_WIDTH, make_line, on_line

TAPE = "#1c1c1c"
ON = "#d1450c"
OFF = "#b9b5a8"


def tape_edges(line, half_width=LINE_HALF_WIDTH):
    """Inner and outer edge of the tape, to draw it with its real width."""
    # Direction of the line at each point: from the previous point to the next.
    tangent = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # Turning (x, y) by 90 degrees gives (y, -x): it points away from the center.
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    return line - half_width * normal, line + half_width * normal


def draw_track(ax, line):
    inner, outer = tape_edges(line)
    ax.fill(*outer.T, color=TAPE)
    ax.fill(*inner.T, color="white")
    ax.set_aspect("equal")
    ax.axis("off")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(seed)
    lines = [make_line(rng) for _ in range(4)]

    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.4])
    for i, line in enumerate(lines):
        draw_track(fig.add_subplot(grid[0, i]), line)

    # Close-up: a 16 x 10 cm window around the first point of the first track.
    line = lines[0]
    cx, cy = line[0]
    points = np.column_stack([rng.uniform(cx - 8, cx + 8, 500), rng.uniform(cy - 5, cy + 5, 500)])
    hits = np.array([on_line(p, line) for p in points])

    ax = fig.add_subplot(grid[1, :])
    inner, outer = tape_edges(line)
    ax.fill(*outer.T, color="#dedbd0")
    ax.fill(*inner.T, color="white")
    ax.scatter(*points[~hits].T, s=14, color=OFF, label="off the line")
    ax.scatter(*points[hits].T, s=14, color=ON, label="on the line")
    ax.set_xlim(cx - 8, cx + 8)
    ax.set_ylim(cy - 5, cy + 5)
    ax.set_aspect("equal")
    ax.set_xlabel("cm")
    ax.set_ylabel("cm")
    ax.legend(loc="upper right")
    ax.set_title(f"{hits.sum()} of {len(points)} random points are on the tape")
    fig.suptitle(f"4 tracks with seed {seed}")

    output = Path(__file__).parent / "outputs" / "stage1.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
