import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from attempt import LOST_REWARD, MAX_STEPS, STRAIGHT, reward, step
from experiment import measure_straight
from qtable import new_table
from train import learning_attempt, train, training_tracks, unseen_tracks

# A tape so long that a robot going straight never reaches its end.
LONG = np.array([[0.0, 0.0], [10000.0, 0.0]])
ON_THE_TAPE = (20.0, 0.0, 0.0)
LEFT, RIGHT = 0, 2


def prefers_straight():
    table = new_table()
    table[:, 1] = 0.001
    return table


def test_reward_without_the_new_values_is_the_same_as_before():
    assert reward([0, 0, 1, 0, 0], False) == 1
    assert reward([0, 1, 0, 0, 0], False) == 0
    assert reward([0, 0, 1, 0, 0], True) == LOST_REWARD
    # Going straight with a bonus of zero changes nothing either.
    assert reward([0, 0, 1, 0, 0], False, STRAIGHT) == 1


def test_bonus_is_added_when_it_goes_straight():
    assert np.isclose(reward([0, 0, 1, 0, 0], False, STRAIGHT, 0.2), 1.2)
    assert np.isclose(reward([0, 1, 0, 0, 0], False, STRAIGHT, 0.2), 0.2)


def test_no_bonus_when_it_turns():
    assert reward([0, 0, 1, 0, 0], False, LEFT, 0.2) == 1
    assert reward([0, 0, 1, 0, 0], False, RIGHT, 0.2) == 1
    assert reward([0, 1, 0, 0, 0], False, LEFT, 0.2) == 0


def test_no_bonus_when_the_line_is_lost():
    assert reward([0, 0, 0, 0, 0], True, STRAIGHT, 0.2) == LOST_REWARD


def test_step_passes_the_bonus_on():
    x, y, angle = ON_THE_TAPE
    assert step(x, y, angle, STRAIGHT, LONG)[4] == 1
    assert np.isclose(step(x, y, angle, STRAIGHT, LONG, straight_bonus=0.2)[4], 1.2)
    assert step(x, y, angle, LEFT, LONG, straight_bonus=0.2)[4] == 1


def test_learning_attempt_passes_the_bonus_on():
    plain, with_bonus = prefers_straight(), prefers_straight()
    learning_attempt(plain, LONG, ON_THE_TAPE, 0.0, np.random.default_rng(0))
    learning_attempt(with_bonus, LONG, ON_THE_TAPE, 0.0, np.random.default_rng(0), straight_bonus=0.5)
    # Every step is worth 1.5 instead of 1, so the same cell grows more.
    assert with_bonus[4, 1] > plain[4, 1] * 1.3


def test_train_with_a_bonus_of_zero_is_the_training_of_stage_6():
    lines = training_tracks()[:2]
    plain, _, _ = train(lines, 4, np.random.default_rng(5))
    zero, _, _ = train(lines, 4, np.random.default_rng(5), straight_bonus=0.0)
    np.testing.assert_array_equal(plain, zero)


def test_train_passes_the_bonus_on():
    lines = training_tracks()[:2]
    plain, _, _ = train(lines, 4, np.random.default_rng(5))
    with_bonus, _, _ = train(lines, 4, np.random.default_rng(5), straight_bonus=0.5)
    assert not np.array_equal(plain, with_bonus)


def test_measure_straight_of_a_robot_that_only_goes_straight():
    # On a curved track it leaves the tape soon: no track completed.
    completed, straight = measure_straight(prefers_straight(), unseen_tracks()[:3], np.random.default_rng(0))
    assert completed == 0
    assert straight == 1.0


def test_measure_straight_of_a_robot_that_only_turns():
    completed, straight = measure_straight(new_table(), unseen_tracks()[:3], np.random.default_rng(0))
    assert completed == 0
    assert straight == 0.0


def test_measure_straight_does_not_change_the_table():
    table = prefers_straight()
    measure_straight(table, unseen_tracks()[:2], np.random.default_rng(0))
    np.testing.assert_array_equal(table, prefers_straight())


def test_measure_straight_counts_the_completed_tracks():
    table, _, _ = train(training_tracks(), 30, np.random.default_rng(0))
    completed, straight = measure_straight(table, unseen_tracks()[:4], np.random.default_rng(1))
    assert completed == 4
    assert 0.0 <= straight <= 1.0
    # run_attempt gives MAX_STEPS steps per completed track, and every step is one action.
    assert isinstance(completed, int)
