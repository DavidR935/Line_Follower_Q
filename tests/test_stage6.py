import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from attempt import MAX_STEPS
from qtable import GAMMA, new_table
from train import EPSILON_END, EXPLORE_PART, epsilon_for, learning_attempt, measure, unseen_tracks, train, training_tracks

# A tape so long that a robot going straight never reaches its end.
LONG = np.array([[0.0, 0.0], [10000.0, 0.0]])
ON_THE_TAPE = (20.0, 0.0, 0.0)


def prefers_straight():
    table = new_table()
    table[:, 1] = 0.001
    return table


def test_epsilon_starts_at_one():
    assert np.isclose(epsilon_for(0, 100), 1.0)


def test_epsilon_goes_down_in_a_straight_line():
    # With 100 attempts the exploring part is the first 60.
    assert np.isclose(epsilon_for(30, 100), 0.5)
    assert np.isclose(epsilon_for(15, 100), 0.75)
    values = [epsilon_for(a, 100) for a in range(100)]
    assert all(later <= earlier for earlier, later in zip(values, values[1:]))


def test_epsilon_stays_at_the_end_value():
    last_exploring = int(EXPLORE_PART * 100)
    for attempt in (last_exploring, 80, 99):
        assert np.isclose(epsilon_for(attempt, 100), EPSILON_END)


def test_epsilon_depends_on_the_part_done_not_on_the_number():
    assert np.isclose(epsilon_for(3, 10), epsilon_for(300, 1000))


def test_learning_attempt_that_follows_the_tape_to_the_end():
    table = prefers_straight()
    steps = learning_attempt(table, LONG, ON_THE_TAPE, 0.0, np.random.default_rng(0))
    assert steps == MAX_STEPS
    # Always situation 4 (00100), going straight, reward 1: only that number grows.
    changed = table != prefers_straight()
    assert changed.sum() == 1 and changed[4, 1]
    assert 15 < table[4, 1] < 1 / (1 - GAMMA)


def test_learning_attempt_that_loses_the_line_is_punished():
    # A table of zeros always picks action 0, turn left, and leaves the tape.
    table = new_table()
    steps = learning_attempt(table, LONG, ON_THE_TAPE, 0.0, np.random.default_rng(0))
    assert 5 < steps < 100
    assert table[0, 0] < 0, "turning left while seeing nothing ended in losing the line"
    assert np.all(table[:, 1:] == 0), "it never tried the other actions"


def test_learning_attempt_explores_with_epsilon():
    table = new_table()
    learning_attempt(table, LONG, ON_THE_TAPE, 1.0, np.random.default_rng(0))
    tried = (table != 0).any(axis=0)
    assert tried.sum() >= 2, "at random it tries more than one action"


def test_train_returns_table_history_and_snapshots():
    lines = training_tracks()[:2]
    table, history, snapshots = train(lines, 6, np.random.default_rng(0), snapshot_at=[0, 3])
    assert table.shape == (32, 3)
    assert len(history) == 6
    assert all(1 <= steps <= MAX_STEPS for steps in history)
    assert sorted(snapshots) == [0, 3]
    assert np.all(snapshots[0] == 0), "before the first attempt it knows nothing"
    assert not np.array_equal(snapshots[3], snapshots[0])
    assert not np.array_equal(snapshots[3], table), "a snapshot is a copy: it does not keep changing"


def test_train_without_snapshots():
    _, history, snapshots = train(training_tracks()[:1], 2, np.random.default_rng(0))
    assert len(history) == 2
    assert snapshots == {}


def test_the_same_seed_trains_the_same_table():
    lines = training_tracks()[:2]
    a, _, _ = train(lines, 4, np.random.default_rng(5))
    b, _, _ = train(lines, 4, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_measure_gives_one_result_per_track():
    lines = unseen_tracks()[:3]
    all_steps, all_totals = measure(new_table(), lines, np.random.default_rng(0))
    assert len(all_steps) == 3 and len(all_totals) == 3
    # A table of zeros always turns left: it loses the line soon.
    assert all(steps < 100 for steps in all_steps)


def test_measure_does_not_change_the_table():
    table = prefers_straight()
    measure(table, unseen_tracks()[:2], np.random.default_rng(0))
    np.testing.assert_array_equal(table, prefers_straight())


def test_training_and_unseen_tracks_are_different():
    for a in training_tracks():
        for b in unseen_tracks():
            assert not np.allclose(a, b)


def test_a_trained_robot_follows_tracks_it_never_saw():
    table, _, _ = train(training_tracks(), 30, np.random.default_rng(0))
    all_steps, _ = measure(table, unseen_tracks()[:5], np.random.default_rng(1))
    assert np.mean(all_steps) > 400
