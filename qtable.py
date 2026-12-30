"""Stage 5: the table the robot learns with.

The table has one row per situation and one column per action. Each number
says how good it has been, so far, to do that action in that situation: the
reward it got right away plus what it expects to keep getting afterwards.
Learning is correcting those numbers a little after every step.
"""

import numpy as np

ALPHA = 0.1  # how much one experience changes a number: 0 is nothing, 1 replaces it
GAMMA = 0.95  # how much the future counts next to the reward of right now


def new_table(n_situations=32, n_actions=3):
    """A table full of zeros: the robot knows nothing yet.

    Shape (n_situations, n_actions): one row per situation, one column per action.
    """
    return np.zeros((n_situations, n_actions))


def best_action(table, s):
    """The action with the biggest number in row `s`: 0, 1 or 2."""
    return int(np.argmax(table[s]))  # np.argmax returns a numpy int, not a Python int


def choose_action(table, s, epsilon, rng):
    """Explore or exploit.

    With probability `epsilon`, explore: return any action at random.
    The rest of the time, exploit: return the best action of row `s`.

    `rng.random()` gives a number between 0 and 1.
    `rng.integers(n)` gives a whole number from 0 to n - 1.
    The number of actions is the number of columns: `table.shape[1]`.
    """
    if rng.random() < epsilon:
        return rng.integers(table.shape[1])
    return best_action(table, s)


def update(table, s, action, r, s2, lost):
    """Corrects one number of the table after one step.

    The robot was in situation `s`, did `action`, got the reward `r` and
    ended up in situation `s2`. `lost` says if it lost the line.

    Steps:
      1. future = the biggest number of row `s2`, or 0 if `lost`
         (after losing the line there is no afterwards).
      2. target = r + GAMMA * future
         What this step says that number should be.
      3. Move the number part of the way to the target:
         table[s, action] += ALPHA * (target - table[s, action])

    It changes the table itself and returns nothing.
    """
    future = 0 if lost else np.max(table[s2])
    target = r + GAMMA * future
    table[s, action] += ALPHA * (target - table[s, action])
