"""Stage 4: one attempt at following the line.

An attempt is a loop: the robot sees a situation, chooses an action, moves,
and gets a reward for how it went. It ends when the robot loses the line or
after MAX_STEPS steps.
"""

import numpy as np

from robot import move
from sensors import read_sensors, sensor_positions, situation
from track import distance_to_line

# What the robot can do, as (left wheel, right wheel) in cm per second.
ACTIONS = [
    (8.0, 20.0),  # 0: turn left
    (20.0, 20.0),  # 1: go straight
    (20.0, 8.0),  # 2: turn right
]
STRAIGHT = 1  # the position of "go straight" in ACTIONS
LOST_DISTANCE = 8.0  # the line is lost when the middle of the bar is farther than this
LOST_REWARD = -10.0
MAX_STEPS = 500


def start_position(line, rng):
    """A random place to start: on the tape, pointing along it, a bit off.

    Picks a point of the track and one of the two directions, then moves the
    robot up to 1.5 cm sideways and turns it up to 0.2 radians, so it always
    has something to correct. Returns (x, y, angle).
    """
    i = rng.integers(len(line))
    direction = 1 if rng.random() < 0.5 else -1
    dx, dy = line[(i + direction) % len(line)] - line[i]
    along = np.arctan2(dy, dx)
    shift = rng.uniform(-1.5, 1.5)
    x = line[i][0] + shift * np.sin(along)
    y = line[i][1] - shift * np.cos(along)
    return x, y, along + rng.uniform(-0.2, 0.2)


def reward(readings, lost, action=None, straight_bonus=0.0):
    """How good the step was, as a number.

    - LOST_REWARD if the robot lost the line.
    - 1 if the middle sensor sees the tape.
    - 0 in any other case.

    The middle sensor is at position `len(readings) // 2`.

    Stage 7 adds two parameters, `action=None` and `straight_bonus=0.0`.
    If the robot is not lost and `action` is STRAIGHT, `straight_bonus` is
    added to the reward. With the default values nothing changes.
    """
    
    if lost:
        return LOST_REWARD
    if readings[len(readings) // 2] == 1:
        r = 1
    else:
        r = 0
    if action == STRAIGHT:
        r += straight_bonus
    return r



def is_lost(x, y, angle, line):
    """True if the robot is too far from the line to find it again.

    Measure the distance from the middle of the bar to the line. The middle
    of the bar is the point of the middle sensor, row 2 of `sensor_positions`.
    It is lost when that distance is greater than LOST_DISTANCE.
    """
    middle_sensor = sensor_positions(x, y, angle)[2]
    return distance_to_line(middle_sensor, line) > LOST_DISTANCE


def step(x, y, angle, action, line, straight_bonus=0.0):
    """One step of the attempt: do `action` and see what happened.

    `action` is 0, 1 or 2: a position in ACTIONS.

    Steps:
      1. Take the two wheel speeds of that action from ACTIONS.
      2. Move the robot with `move`.
      3. Read the sensors at the new place.
      4. Check if it is lost.
      5. Return x, y, angle, readings, the reward and lost, in that order.

    Stage 7 adds the parameter `straight_bonus=0.0`. It is passed on to
    `reward`, together with `action`.
    """
    left, right = ACTIONS[action]
    x, y, angle = move(x, y, angle, left, right)
    readings = read_sensors(x, y, angle, line)
    lost = is_lost(x, y, angle, line)
    return x, y, angle, readings, reward(readings, lost, action=action, straight_bonus=straight_bonus), lost



def run_attempt(line, start, choose):
    """A whole attempt, from `start` until the line is lost or MAX_STEPS.

    `start` is (x, y, angle).
    `choose` is a function: it receives the situation number and returns
    the action to do. Call it as `choose(situation(readings))`.

    Before the loop: unpack `start`, read the sensors, start `total` at 0,
    `steps` at 0 and `path` as a list with the first (x, y).

    In each turn of the loop:
      1. Ask `choose` for an action.
      2. Do one `step`.
      3. Add the reward to `total`, add 1 to `steps`, add (x, y) to `path`.
      4. Stop if it is lost.

    Returns (steps, total, path).
    """
    x, y , angle = start
    readings = read_sensors(x, y, angle, line)
    total = 0
    steps = 0
    path = [(x, y)]
    while steps < MAX_STEPS:
        action = choose(situation(readings))
        x, y, angle, readings, r, lost = step(x, y, angle, action, line)
        total += r
        steps += 1
        path.append((x, y))
        if lost:
            break

    return steps, total, path