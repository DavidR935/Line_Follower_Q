"""The experiment on a hard track, as one animation. Usage: python showcase.py [seed]

Two robots trained the same way, one of them with the bonus for going
straight, run one lap of a track with much tighter curves than the ones they
trained on. Same start for both. The path is orange where the robot went
straight and gray where it turned.

`seed` picks the random numbers of the two trainings (default 0).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

from attempt import STRAIGHT, step
from experiment import ATTEMPTS
from qtable import best_action
from robot import DT, WHEEL_BASE
from sensors import read_sensors, sensor_positions, situation
from stage1 import tape_edges
from train import train, training_tracks

BONUS = 0.2
EVERY = 3  # one picture every 3 steps
HOLD = 50  # pictures the last moment stays on screen
MAX_LAP_STEPS = 3000

PAGE = "#0f0f0f"
CARD = "#f6f3ec"
PANEL = "#fdfcf8"
INK = "#1c1c1c"
TAPE = "#d8d4c7"
ACCENT = "#d1450c"
GRAY = "#8c8878"
LIGHT = "#f2efe6"
DIM = "#8a877d"
DISPLAY = ["Impact", "DejaVu Sans"]
MONO = ["Consolas", "DejaVu Sans Mono"]
TEXT = ["Segoe UI", "DejaVu Sans"]
W, H = 1000, 760  # the picture, in pixels


def hard_track(n=600, waves=(2, 3, 5, 7), sizes=(10, 8, 6, 4), seed=0):
    """A closed track with bigger and faster waves than the ones of `make_line`.

    With the default values it is the track of the animation. `hard_check.py`
    also uses other values to make an even tighter one.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radius = np.full(n, 60.0)
    for wave, size in zip(waves, sizes):
        radius += size * np.cos(wave * angles + rng.uniform(0, 2 * np.pi))
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def tightest_curve(line):
    """Radius, in cm, of the tightest curve of a track."""
    d1 = (np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)) / 2
    d2 = np.roll(line, -1, axis=0) - 2 * line + np.roll(line, 1, axis=0)
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    return float(np.min(np.linalg.norm(d1, axis=1) ** 3 / cross))


def record_lap(table, track, start=0, direction=1):
    """One lap without exploring, from point number `start` of the track.

    `direction` is 1 to follow the points in order and -1 to go the other way.
    It does not use `run_attempt` because a lap here is longer than MAX_STEPS.
    Returns a list with one (x, y, angle, action, covered) per step, where
    `covered` is the part of the track done so far, from 0 to 1. If the robot
    loses the line the list ends there, with `covered` below 1.
    """
    n = len(track)
    dx, dy = track[(start + direction) % n] - track[start]
    x, y, angle = track[start][0], track[start][1], np.arctan2(dy, dx)
    readings = read_sensors(x, y, angle, track)
    nearest, points_done = start, 0
    moments = []
    for _ in range(MAX_LAP_STEPS):
        action = best_action(table, situation(readings))
        x, y, angle, readings, _, lost = step(x, y, angle, action, track)
        if lost:
            break
        # How many points of the track it moved forward in this step.
        now = int(np.argmin(np.linalg.norm(track - (x, y), axis=1)))
        points_done += direction * ((now - nearest + n // 2) % n - n // 2)
        nearest = now
        moments.append((x, y, angle, action, min(points_done / n, 1.0)))
        if points_done >= n:
            break
    return moments


class Runner:
    """Everything that is drawn for one robot: its panel, its path and its numbers."""

    def __init__(self, fig, page, moments, track, left, label, color):
        self.moments = moments
        self.lap_steps = len(moments)
        self.points = np.array([(x, y) for x, y, _, _, _ in moments])
        self.actions = np.array([action for _, _, _, action, _ in moments])
        self.covered = np.array([covered for _, _, _, _, covered in moments])
        self.color = color

        page.text(left, 537, label, color=color, fontsize=10, family=MONO, va="center")
        ax = fig.add_axes([left / W, 232 / H, 290 / W, 290 / H])
        ax.set_facecolor(PANEL)
        inner, outer = tape_edges(track)
        ax.fill(*outer.T, color=TAPE)
        ax.fill(*inner.T, color=PANEL)
        low, high = track.min(axis=0), track.max(axis=0)
        (cx, cy), reach = (low + high) / 2, (high - low).max() / 2 + 9
        ax.set_xlim(cx - reach, cx + reach)
        ax.set_ylim(cy - reach, cy + reach)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(INK)
            side.set_linewidth(1.5)

        # The path, as one short piece per step: orange if it went straight.
        start = np.vstack([self.points[:1], self.points[:-1]])
        self.pieces = np.stack([start, self.points], axis=1)
        self.piece_colors = np.where(self.actions[:, None] == STRAIGHT, ACCENT, GRAY).ravel().tolist()
        self.trail = LineCollection([], linewidths=4.5, capstyle="round")
        ax.add_collection(self.trail)
        # The start line, across the tape at the first point of the track.
        along = track[1] - track[0]
        across = 5 * np.array([-along[1], along[0]]) / np.linalg.norm(along)
        ax.plot(*np.array([track[0] - across, track[0] + across]).T, color=INK, linewidth=2, zorder=3)
        self.body = plt.Circle((0, 0), WHEEL_BASE / 2, facecolor=INK, edgecolor=PANEL, linewidth=1.2, zorder=5)
        ax.add_patch(self.body)
        (self.neck,) = ax.plot([], [], color=INK, linewidth=2.5, zorder=4)
        (self.bar,) = ax.plot([], [], color=INK, linewidth=3, solid_capstyle="round", zorder=4)

        self.clock = page.text(left, 156, "", color=color, fontsize=40, family=DISPLAY, va="center")
        self.caption = page.text(left, 122, "", color=DIM, fontsize=10, family=MONO, va="top", linespacing=1.6)

    def draw(self, step_number, what, last_line=""):
        i = min(step_number, self.lap_steps - 1)
        x, y, angle, _, _ = self.moments[i]
        self.trail.set_segments(self.pieces[: i + 1])
        self.trail.set_color(self.piece_colors[: i + 1])
        self.body.center = (x, y)
        sensors = sensor_positions(x, y, angle)
        self.bar.set_data(sensors[[0, -1], 0], sensors[[0, -1], 1])
        self.neck.set_data([x, sensors[2, 0]], [y, sensors[2, 1]])
        straight = np.mean(self.actions[: i + 1] == STRAIGHT)
        self.clock.set_text(f"{(i + 1) * DT:.1f} s")
        state = "lap done" if step_number >= self.lap_steps - 1 else "running"
        self.caption.set_text(f"{what} · {state}\nstraight in {straight:.0%} of its steps{last_line}")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    track = hard_track()
    tight = tightest_curve(track)
    usual = min(tightest_curve(line) for line in training_tracks())

    laps = {}
    for bonus in (0.0, BONUS):
        print(f"Training a robot with bonus {bonus}, {ATTEMPTS[-1]} attempts...")
        table, _, _ = train(training_tracks(), ATTEMPTS[-1], np.random.default_rng(seed), straight_bonus=bonus)
        laps[bonus] = record_lap(table, track)
        done = "finished the lap" if laps[bonus][-1][4] >= 1.0 else "lost the line"
        straight = np.mean([action == STRAIGHT for _, _, _, action, _ in laps[bonus]])
        print(f"  it {done} after {len(laps[bonus]) * DT:.1f} s, straight in {straight:.0%} of its steps")
    print(f"Tightest curve: {tight:.1f} cm here, {usual:.1f} cm on the training tracks")

    fig = plt.figure(figsize=(W / 80, H / 80), facecolor=PAGE)
    page = fig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, W)
    page.set_ylim(0, H)
    page.axis("off")

    page.text(40, 728, "LINE FOLLOWER  ·  TABULAR Q-LEARNING  ·  STAGE 7", color=DIM, fontsize=10, family=MONO, va="center")
    page.text(40, 684, "A BONUS FOR GOING STRAIGHT", color=ACCENT, fontsize=38, family=DISPLAY, va="center")
    page.text(40, 640, "on a track it never saw", color=LIGHT, fontsize=24, family=DISPLAY, va="center")
    page.text(
        40,
        593,
        f"Two robots, {ATTEMPTS[-1]} attempts each on four gentle tracks. One also earned +{BONUS} for every straight step.\n"
        f"Here the curves are {usual / tight:.0f} times tighter. Same start, one lap.",
        color=LIGHT,
        fontsize=12,
        family=TEXT,
        va="center",
        linespacing=1.5,
    )
    page.add_patch(FancyBboxPatch((40, 215), 920, 340, boxstyle="round,pad=0,rounding_size=10", color=CARD))
    page.plot([40, 960], [194, 194], color=ACCENT, linewidth=1.5)
    page.text(40, 30, f"real run  ·  seed {seed}  ·  orange path = went straight, gray = turned", color=DIM, fontsize=9.5, family=MONO, va="center")

    plain = Runner(fig, page, laps[0.0], track, 60, "NO BONUS", GRAY)
    plain.clock.set_color(LIGHT)
    bonus = Runner(fig, page, laps[BONUS], track, 370, f"BONUS {BONUS}", ACCENT)

    page.text(700, 537, "TRACK COVERED", color=GRAY, fontsize=10, family=MONO, va="center")
    chart = fig.add_axes([718 / W, 259 / H, 215 / W, 250 / H])
    chart.set_facecolor(CARD)
    last_second = max(plain.lap_steps, bonus.lap_steps) * DT
    chart.set_xlim(0, last_second * 1.04)
    chart.set_ylim(0, 108)
    chart.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    chart.set_xticks([0, 10, 20, 30], ["0", "10", "20", "30 s"])
    chart.tick_params(length=0, labelsize=8.5, labelcolor=GRAY, labelfontfamily=MONO)
    chart.grid(axis="y", color="#dedacd", linewidth=0.8)
    chart.set_axisbelow(True)
    for side in chart.spines.values():
        side.set_visible(False)
    curves = {}
    for runner in (plain, bonus):
        (line,) = chart.plot([], [], color=runner.color, linewidth=2.2, solid_capstyle="round")
        (dot,) = chart.plot([], [], "o", color=runner.color, markersize=6)
        tag = chart.text(0, 0, "", color=runner.color, fontsize=10, family=MONO, ha="right", va="bottom")
        curves[runner] = (line, dot, tag)

    page.text(700, 156, f"{tight:.0f} cm", color=LIGHT, fontsize=40, family=DISPLAY, va="center")
    page.text(700, 122, f"tightest curve on this track\n{usual:.0f} cm on the ones it trained on", color=DIM, fontsize=10, family=MONO, va="top", linespacing=1.6)

    last_step = max(plain.lap_steps, bonus.lap_steps) - 1
    shown = list(range(0, last_step, EVERY)) + [last_step] * HOLD

    def draw(step_number):
        plain.draw(step_number, "without the bonus")
        # Once both are done, say who won and by how much.
        ahead = (plain.lap_steps - bonus.lap_steps) * DT
        verdict = f"\n{abs(ahead):.1f} s {'ahead' if ahead > 0 else 'behind'}" if step_number >= last_step else ""
        bonus.draw(step_number, "with the bonus", verdict)
        for runner, (line, dot, tag) in curves.items():
            i = min(step_number, runner.lap_steps - 1)
            seconds = np.arange(1, i + 2) * DT
            line.set_data(seconds, 100 * runner.covered[: i + 1])
            dot.set_data([seconds[-1]], [100 * runner.covered[i]])
            if step_number >= runner.lap_steps - 1:
                tag.set_position((seconds[-1] - 0.6, 101.5))
                tag.set_text(f"{seconds[-1]:.1f}")

    animation = FuncAnimation(fig, draw, frames=shown, interval=50)
    output = Path(__file__).parent / "outputs" / "showcase.gif"
    output.parent.mkdir(exist_ok=True)
    print("Saving the animation, this takes about a minute...")
    animation.save(output, writer=PillowWriter(fps=20), dpi=80, savefig_kwargs={"facecolor": PAGE})
    print(f"Animation saved to {output}")
