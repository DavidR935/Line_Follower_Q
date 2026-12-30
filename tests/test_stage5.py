import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from qtable import ALPHA, GAMMA, best_action, choose_action, new_table, update


def test_new_table_is_all_zeros():
    table = new_table()
    assert table.shape == (32, 3)
    assert np.all(table == 0)


def test_new_table_can_have_other_sizes():
    assert new_table(8, 3).shape == (8, 3)
    assert new_table(2, 2).shape == (2, 2)


def test_best_action_is_the_biggest_number_of_the_row():
    table = np.array([[0.1, 0.7, 0.3], [5.0, -1.0, 2.0], [-3.0, -2.0, -1.0]])
    assert best_action(table, 0) == 1
    assert best_action(table, 1) == 0
    assert best_action(table, 2) == 2


def test_best_action_is_a_whole_number():
    table = np.array([[0.1, 0.7, 0.3]])
    assert isinstance(best_action(table, 0), (int, np.integer))


def test_epsilon_zero_always_exploits():
    table = np.array([[0.1, 0.7, 0.3], [5.0, -1.0, 2.0]])
    rng = np.random.default_rng(0)
    assert all(choose_action(table, 0, 0.0, rng) == 1 for _ in range(200))
    assert all(choose_action(table, 1, 0.0, rng) == 0 for _ in range(200))


def test_epsilon_one_always_explores():
    table = np.array([[0.1, 0.7, 0.3]])
    rng = np.random.default_rng(0)
    counts = np.bincount([choose_action(table, 0, 1.0, rng) for _ in range(3000)], minlength=3)
    # Each of the 3 actions comes out about a third of the time.
    assert np.all(counts > 850) and np.all(counts < 1150)


def test_epsilon_in_between_mixes_both():
    table = np.array([[0.1, 0.7, 0.3]])
    rng = np.random.default_rng(1)
    actions = [choose_action(table, 0, 0.3, rng) for _ in range(4000)]
    # Best action: the 70% of exploiting plus a third of the 30% of exploring = 80%.
    assert 0.76 < np.mean(np.array(actions) == 1) < 0.84
    assert set(actions) == {0, 1, 2}


def test_the_same_seed_gives_the_same_choices():
    table = np.array([[0.1, 0.7, 0.3]])
    a = [choose_action(table, 0, 0.5, np.random.default_rng(4)) for _ in range(5)]
    b = [choose_action(table, 0, 0.5, np.random.default_rng(4)) for _ in range(5)]
    assert a == b


def test_first_update_by_hand():
    # Everything is zero. Reward 1, and the next row promises nothing yet.
    # target = 1 + 0.95 * 0 = 1.   0 + 0.1 * (1 - 0) = 0.1
    table = np.zeros((2, 3))
    update(table, 0, 1, 1.0, 1, False)
    assert np.isclose(table[0, 1], 0.1)


def test_update_adds_the_future_by_hand():
    # The next row's best number is 2.
    # target = 1 + 0.95 * 2 = 2.9.   0.1 + 0.1 * (2.9 - 0.1) = 0.38
    table = np.array([[0.0, 0.1, 0.0], [0.0, 2.0, -5.0]])
    update(table, 0, 1, 1.0, 1, False)
    assert np.isclose(table[0, 1], 0.38)


def test_losing_the_line_has_no_future_by_hand():
    # Lost: the next row is ignored even if it promises a lot.
    # target = -10.   0 + 0.1 * (-10 - 0) = -1
    table = np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0]])
    update(table, 0, 2, -10.0, 1, True)
    assert np.isclose(table[0, 2], -1.0)


def test_update_changes_only_one_number():
    table = np.array([[0.0, 0.1, 0.0], [0.0, 2.0, -5.0]])
    before = table.copy()
    update(table, 0, 1, 1.0, 1, False)
    changed = table != before
    assert changed.sum() == 1 and changed[0, 1]


def test_update_uses_alpha_and_gamma():
    table = np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    update(table, 0, 0, 2.0, 1, False)
    assert np.isclose(table[0, 0], 1.0 + ALPHA * (2.0 + GAMMA * 4.0 - 1.0))


def test_the_same_experience_many_times_settles():
    # Always situation 0, action 1, reward 1, back to situation 0.
    # The number settles at 1 + 0.95 + 0.95^2 + ... = 1 / (1 - GAMMA) = 20.
    table = np.zeros((1, 3))
    for _ in range(3000):
        update(table, 0, 1, 1.0, 0, False)
    assert np.isclose(table[0, 1], 1 / (1 - GAMMA), rtol=1e-3)
