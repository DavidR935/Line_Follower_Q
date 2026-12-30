"""Stage 7: our own experiment, a bonus for going straight.

The robot of stage 6 follows the line but never goes straight: it turns left
and right all the time. Here it gets a small extra reward every time it
chooses to go straight, and we measure what changes.
"""

from attempt import MAX_STEPS, STRAIGHT, run_attempt, start_position
from qtable import best_action

BONUSES = [0.0, 0.05, 0.2, 0.5, 1.0]  # the sizes of the bonus we compare
ATTEMPTS = [30, 100]  # and the two lengths of training


def measure_straight(table, lines, rng):
    """Tests a table without exploring and counts how often it goes straight.

    It is `measure` with a `choose` function that also writes down every
    action it picks.

    Before the loop: `actions` as an empty list and `completed` at 0.

    Then define, inside this function, the function `choose(s)`:
      1. action = best_action(table, s)
      2. Add `action` to the list `actions`.
      3. Return `action`.

    For each track of `lines`:
      1. Run a `run_attempt` from a `start_position`, with `choose`.
      2. If it lasted MAX_STEPS steps, add 1 to `completed`.

    Returns (completed, straight):
      completed: how many tracks it followed to the end.
      straight: the share of all the steps in which it went straight, from
                0 to 1. That is how many times STRAIGHT is in `actions`,
                divided by how many actions there are.
    """
    actions = []
    completed = 0
    def choose(s):
        action = best_action(table, s)
        actions.append(action)
        return action
    for line in lines:
        steps, total, path = run_attempt(line, start_position(line, rng), choose)
        if steps == MAX_STEPS:
            completed += 1
    straight = actions.count(STRAIGHT) / len(actions)
    return completed, straight
