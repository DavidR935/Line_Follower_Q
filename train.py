"""Stage 6: training the robot and measuring it.

Training is many attempts in a row with the same table. In each one the
robot explores a bit less than in the one before. Measuring is done with the
finished table, without exploring, on tracks it never trained on.
"""

import numpy as np

from attempt import MAX_STEPS, run_attempt, start_position, step
from qtable import best_action, choose_action, new_table, update
from sensors import read_sensors, situation
from track import make_line

N_ATTEMPTS = 30
EXPLORE_PART = 0.6  # the part of the training in which exploring goes down
EPSILON_END = 0.01  # how much it still explores after that


def training_tracks():
    """The 4 tracks the robot trains on."""
    return [make_line(np.random.default_rng(1000 + i)) for i in range(4)]


def unseen_tracks():
    """50 other tracks, only for measuring. The robot never trains on them."""
    return [make_line(np.random.default_rng(2000 + i)) for i in range(50)]


def epsilon_for(attempt, n_attempts):
    """How much the robot explores in attempt number `attempt` (the first is 0).

    It starts at 1 (everything at random) and goes down in a straight line.
    It reaches EPSILON_END when EXPLORE_PART of the attempts are done and
    stays there.

    Steps:
      1. done = attempt / (EXPLORE_PART * n_attempts)
         0 at the start, 1 when the exploring part ends.
      2. epsilon = 1 - done
      3. Return the bigger of epsilon and EPSILON_END.
    """
    done = attempt / (EXPLORE_PART * n_attempts)
    epsilon = 1 - done
    return max(epsilon, EPSILON_END)


def learning_attempt(table, line, start, epsilon, rng, straight_bonus=0.0):
    """One attempt in which the robot learns. Returns how many steps it lasted.

    It is the loop of `run_attempt` with two changes: the action comes from
    `choose_action`, and after every step the table is corrected with `update`.

    Before the loop: unpack `start`, get the first situation `s` from the
    sensors and start `steps` at 0.

    In each turn of the loop:
      1. action = choose_action(table, s, epsilon, rng)
      2. Do one `step`.
      3. s2 = the situation of the new readings.
      4. update(table, s, action, r, s2, lost)
      5. s = s2, and add 1 to `steps`.
      6. Stop if it is lost.

    Stage 7 adds the parameter `straight_bonus=0.0`. It is passed on to `step`.
    """
    x, y, angle = start
    s = situation(read_sensors(x, y, angle, line))
    steps = 0
    while steps < MAX_STEPS:
        action = choose_action(table, s, epsilon, rng)
        x, y, angle, readings, r, lost = step(x, y, angle, action, line, straight_bonus=straight_bonus)
        s2 = situation(readings)
        update(table, s, action, r, s2, lost)
        s = s2
        steps += 1
        if lost:
            break
    return steps


def train(lines, n_attempts, rng, snapshot_at=(), straight_bonus=0.0):
    """Trains a new table with `n_attempts` attempts.

    `lines` are the training tracks; attempt number i uses track i % len(lines).
    `snapshot_at` is a list of attempt numbers. Before each of those attempts
    a copy of the table is saved, to see later how much it knew at that point.

    Before the loop: a new table, `history` as an empty list and `snapshots`
    as an empty dictionary.

    In each attempt:
      1. If `attempt` is in `snapshot_at`: snapshots[attempt] = table.copy()
      2. Pick the track and the epsilon of this attempt.
      3. Run a `learning_attempt` from a `start_position` and add its steps
         to `history`.

    Returns (table, history, snapshots).

    Stage 7 adds the parameter `straight_bonus=0.0`. It is passed on to
    `learning_attempt`.
    """
    table = new_table()
    history = []
    snapshots = {}
    for attempt in range(n_attempts):
        if attempt in snapshot_at:
            snapshots[attempt] = table.copy()
        line = lines[attempt % len(lines)]
        epsilon = epsilon_for(attempt, n_attempts)
        steps = learning_attempt(table, line, start_position(line, rng), epsilon, rng, straight_bonus=straight_bonus)
        history.append(steps)
    return table, history, snapshots


def measure(table, lines, rng):
    """Tests a table without exploring: one attempt on each track of `lines`.

    Each attempt is a `run_attempt` from a `start_position`. The `choose`
    function is `lambda s: best_action(table, s)`: always the best action.

    Returns (all_steps, all_totals): two lists with the steps and the total
    reward of each attempt.
    """
    all_steps = []
    all_totals = []
    for line in lines:
        steps, total, path = run_attempt(line, start_position(line, rng), lambda s: best_action(table, s))
        all_steps.append(steps)
        all_totals.append(total)
    return all_steps, all_totals
