"""Animation of a trained robot on a track it never saw. Usage: python animate.py [bonus] [seed]

`bonus` is the bonus for going straight used in the training (default 0.2;
try 0 to see the robot of stage 6). `seed` picks the random numbers of the
training (default 0).

Left: the whole track and the path so far. Right: a close-up that follows the
robot, with its five sensors. A sensor is orange when it sees the tape.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from attempt import MAX_STEPS, start_position, step
from experiment import ATTEMPTS
from qtable import best_action
from robot import DT, WHEEL_BASE
from sensors import read_sensors, sensor_positions, situation
from stage1 import OFF, ON, TAPE, draw_track, tape_edges
from train import train, training_tracks, unseen_tracks

ACTION_NAMES = ["turns left", "goes straight", "turns right"]
ROBOT = "#2a6f97"
EVERY = 2  # one picture every 2 steps
WINDOW = 14.0  # the close-up shows this many cm to each side of the robot


def record(table, track, start):
    """Runs one attempt without exploring and keeps everything needed to draw it."""
    x, y, angle = start
    readings = read_sensors(x, y, angle, track)
    moments = []
    for _ in range(MAX_STEPS):
        action = best_action(table, situation(readings))
        moments.append((x, y, angle, readings, action))
        x, y, angle, readings, _, lost = step(x, y, angle, action, track)
        if lost:
            break
    return moments


if __name__ == "__main__":
    bonus = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    print(f"Training a robot with bonus {bonus}, {ATTEMPTS[-1]} attempts...")
    table, _, _ = train(training_tracks(), ATTEMPTS[-1], np.random.default_rng(seed), straight_bonus=bonus)
    track = unseen_tracks()[0]
    moments = record(table, track, start_position(track, np.random.default_rng(1)))
    path = np.array([(x, y) for x, y, _, _, _ in moments])
    print(f"It followed the line for {len(moments)} steps, {len(moments) * DT:.0f} seconds of robot time")

    fig, (whole, close) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.88, wspace=0.05)
    title = fig.suptitle("", fontsize=13)

    draw_track(whole, track)
    (trail,) = whole.plot([], [], color=ON, linewidth=2)
    (dot,) = whole.plot([], [], "o", color=ROBOT, markersize=9)

    inner, outer = tape_edges(track)
    close.fill(*outer.T, color=TAPE)
    close.fill(*inner.T, color="white")
    close.set_aspect("equal")
    close.set_xticks([])
    close.set_yticks([])
    body = plt.Circle((0, 0), WHEEL_BASE / 2, fill=False, color=ROBOT, linewidth=2)
    close.add_patch(body)
    (nose,) = close.plot([], [], color=ROBOT, linewidth=2)
    (bar,) = close.plot([], [], color=ROBOT, linewidth=1.5)
    sensor_dots = close.scatter(np.zeros(5), np.zeros(5), s=110, edgecolors="white", zorder=3)

    def draw(i):
        x, y, angle, readings, action = moments[i]
        trail.set_data(path[: i + 1, 0], path[: i + 1, 1])
        dot.set_data([x], [y])

        close.set_xlim(x - WINDOW, x + WINDOW)
        close.set_ylim(y - WINDOW, y + WINDOW)
        body.center = (x, y)
        nose.set_data([x, x + WHEEL_BASE / 2 * np.cos(angle)], [y, y + WHEEL_BASE / 2 * np.sin(angle)])
        points = sensor_positions(x, y, angle)
        bar.set_data(points[:, 0], points[:, 1])
        sensor_dots.set_offsets(points)
        sensor_dots.set_facecolors([ON if reading else OFF for reading in readings])

        seen = "".join(str(reading) for reading in readings)
        title.set_text(f"Step {i + 1} of {len(moments)}    sees {seen}    {ACTION_NAMES[action]}")

    animation = FuncAnimation(fig, draw, frames=range(0, len(moments), EVERY), interval=1000 * DT * EVERY / 2)
    output = Path(__file__).parent / "outputs" / "robot.gif"
    output.parent.mkdir(exist_ok=True)
    print("Saving the animation, this takes about a minute...")
    animation.save(output, writer=PillowWriter(fps=20), dpi=70)
    print(f"Animation saved to {output}")
