"""Stage 2: the robot.

It has two wheels, one on each side, and no steering wheel: it turns by
spinning one wheel faster than the other. Distances are in centimeters,
speeds in centimeters per second and angles in radians.
"""

import numpy as np

WHEEL_BASE = 10.0  # distance between the two wheels
DT = 0.05  # seconds that pass in one step


def move(x, y, angle, left, right, dt=DT):
    """Where the robot is after one step of `dt` seconds.

    `x`, `y`: the center of the robot, halfway between the wheels.
    `angle`: where it points. 0 is to the right (+x) and it grows
    counterclockwise, so π/2 is up.
    `left`, `right`: the speed of each wheel.

    Steps:
      1. forward = the average of the two wheel speeds
      2. turn = (right - left) / WHEEL_BASE   (radians per second)
      3. New position: advance `forward * dt` in the direction of `angle`.
         x changes with cos(angle) and y with sin(angle).
      4. New angle: angle + turn * dt

    The position uses the angle from before the turn: first it moves,
    then it turns.

    Returns (x, y, angle).
    """
    forward = (left + right) / 2
    turn = (right - left) / WHEEL_BASE
    x += forward * dt * np.cos(angle)
    y += forward * dt * np.sin(angle)
    angle += turn * dt
    return x, y, angle
