import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from attempt import ACTIONS, LOST_DISTANCE, LOST_REWARD, MAX_STEPS, is_lost, reward, run_attempt, start_position, step
from track import distance_to_line, distance_to_segment, make_line

# A big square of tape. Its bottom side runs along y = 0, from x = 0 to x = 100.
SQUARE = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
# A tape so long that a robot going straight never reaches its end.
LONG = np.array([[0.0, 0.0], [10000.0, 0.0]])


def always_straight(situation_number):
    return 1


def test_reward_when_the_middle_sensor_sees_the_tape():
    assert reward([0, 0, 1, 0, 0], False) == 1
    assert reward([0, 1, 1, 0, 0], False) == 1


def test_reward_is_zero_when_the_middle_sensor_is_off():
    assert reward([0, 1, 0, 0, 0], False) == 0
    assert reward([1, 1, 0, 1, 1], False) == 0
    assert reward([0, 0, 0, 0, 0], False) == 0


def test_losing_the_line_is_punished_whatever_it_sees():
    assert reward([0, 0, 0, 0, 0], True) == LOST_REWARD
    assert reward([0, 0, 1, 0, 0], True) == LOST_REWARD


def test_reward_works_with_other_bar_sizes():
    assert reward([0, 1, 0], False) == 1
    assert reward([1, 0, 0], False) == 0


def test_not_lost_while_the_bar_is_near_the_tape():
    assert not is_lost(20.0, 0.0, 0.0, SQUARE)
    assert not is_lost(20.0, LOST_DISTANCE - 0.1, 0.0, SQUARE)


def test_lost_when_the_bar_is_far_from_the_tape():
    assert is_lost(20.0, LOST_DISTANCE + 0.1, 0.0, SQUARE)
    assert is_lost(50.0, 50.0, 0.0, SQUARE)


def test_is_lost_answers_true_or_false():
    assert isinstance(is_lost(20.0, 0.0, 0.0, SQUARE), (bool, np.bool_))


def test_step_straight_along_the_tape():
    x, y, angle, readings, r, lost = step(20.0, 0.0, 0.0, 1, SQUARE)
    assert np.allclose([x, y, angle], [21.0, 0.0, 0.0])
    assert list(readings) == [0, 0, 1, 0, 0]
    assert r == 1
    assert not lost


def test_step_uses_the_wheels_of_the_action():
    left, right = ACTIONS[0]
    assert right > left, "action 0 turns left"
    _, _, angle_left, _, _, _ = step(20.0, 0.0, 0.0, 0, SQUARE)
    _, _, angle_right, _, _, _ = step(20.0, 0.0, 0.0, 2, SQUARE)
    assert angle_left > 0 > angle_right
    assert np.isclose(angle_left, -angle_right)


def test_step_far_from_the_tape_is_lost_and_punished():
    _, _, _, readings, r, lost = step(50.0, 50.0, 0.0, 1, SQUARE)
    assert list(readings) == [0, 0, 0, 0, 0]
    assert lost
    assert r == LOST_REWARD


def test_attempt_ends_when_the_line_is_lost():
    # Going straight along the bottom side, the robot runs past the corner.
    # The bar starts at x = 26.5 and moves 1 cm per step.
    # Steps 1 to 74: the middle sensor is on the tape (bar at x <= 101).
    # Steps 75 to 81: it sees nothing, but it is not lost yet.
    # Step 82: the bar is at x = 108.5, more than 8 cm past the tape. Lost.
    steps, total, path = run_attempt(SQUARE, (20.5, 0.0, 0.0), always_straight)
    assert steps == 82
    assert np.isclose(total, 74 * 1 + 7 * 0 + LOST_REWARD)
    assert len(path) == steps + 1
    assert np.allclose(path[0], [20.5, 0.0])
    assert np.allclose(path[-1], [102.5, 0.0])


def test_attempt_stops_at_max_steps():
    steps, total, path = run_attempt(LONG, (20.0, 0.0, 0.0), always_straight)
    assert steps == MAX_STEPS
    assert np.isclose(total, MAX_STEPS)
    assert len(path) == MAX_STEPS + 1


def test_choose_receives_the_situation_number():
    seen = []

    def remember(situation_number):
        seen.append(situation_number)
        return 1

    steps, _, _ = run_attempt(SQUARE, (20.5, 0.0, 0.0), remember)
    assert len(seen) == steps
    assert seen[0] == 4, "00100 is situation 4"
    assert seen[-1] == 0, "just before it is lost it sees nothing"


def test_start_position_is_on_the_tape_and_repeatable():
    line = make_line(np.random.default_rng(0))
    for seed in range(20):
        x, y, angle = start_position(line, np.random.default_rng(seed))
        assert distance_to_line(np.array([x, y]), line) <= 1.5 + 1e-9
    a = start_position(line, np.random.default_rng(3))
    b = start_position(line, np.random.default_rng(3))
    assert np.allclose(a, b)


def test_fast_distance_to_line_matches_distance_to_segment():
    line = make_line(np.random.default_rng(5))
    rng = np.random.default_rng(6)
    for p in rng.uniform(-80, 80, (40, 2)):
        slow = min(distance_to_segment(p, a, b) for a, b in zip(line, np.roll(line, -1, axis=0)))
        assert np.isclose(distance_to_line(p, line), slow)
