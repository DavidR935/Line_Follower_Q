import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from track import MEAN_RADIUS, distance_to_line, distance_to_segment, make_line, on_line

A = np.array([2.0, 1.0])
B = np.array([8.0, 1.0])
SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])


def test_point_above_the_middle_of_the_segment():
    assert np.isclose(distance_to_segment(np.array([5.0, 5.0]), A, B), 4.0)


def test_point_past_the_end_measures_to_the_end():
    # Closest point is B (8, 1): a 3-4-5 triangle.
    assert np.isclose(distance_to_segment(np.array([11.0, 5.0]), A, B), 5.0)


def test_point_before_the_start_measures_to_the_start():
    # Closest point is A (2, 1): a 3-4-5 triangle.
    assert np.isclose(distance_to_segment(np.array([-1.0, -3.0]), A, B), 5.0)


def test_point_on_the_segment_is_at_distance_zero():
    assert np.isclose(distance_to_segment(np.array([6.0, 1.0]), A, B), 0.0)


def test_diagonal_segment():
    a, b = np.array([0.0, 0.0]), np.array([4.0, 4.0])
    assert np.isclose(distance_to_segment(np.array([0.0, 4.0]), a, b), np.sqrt(8))


def test_distance_is_a_plain_number():
    d = distance_to_segment(np.array([5.0, 5.0]), A, B)
    assert np.ndim(d) == 0


def test_distance_to_line_uses_the_closing_segment():
    # The left side of the square goes from the last point back to the first.
    assert np.isclose(distance_to_line(np.array([-3.0, 5.0]), SQUARE), 3.0)
    assert np.isclose(distance_to_line(np.array([5.0, 5.0]), SQUARE), 5.0)


def test_on_line_near_and_far():
    assert on_line(np.array([5.0, 0.5]), SQUARE, half_width=1.0)
    assert on_line(np.array([-0.5, 5.0]), SQUARE, half_width=1.0)
    assert not on_line(np.array([5.0, 1.5]), SQUARE, half_width=1.0)
    assert not on_line(np.array([5.0, 5.0]), SQUARE, half_width=1.0)


def test_on_line_counts_the_edge_of_the_tape():
    assert on_line(np.array([5.0, 1.0]), SQUARE, half_width=1.0)


def test_on_line_answers_true_or_false():
    assert isinstance(on_line(np.array([5.0, 0.5]), SQUARE), (bool, np.bool_))


def test_every_point_of_a_track_is_on_its_own_line():
    line = make_line(np.random.default_rng(0))
    assert line.shape == (300, 2)
    for p in line[::25]:
        assert on_line(p, line)
    assert not on_line(np.array([0.0, 0.0]), line)


def test_track_stays_near_the_mean_radius():
    for seed in range(20):
        r = np.linalg.norm(make_line(np.random.default_rng(seed)), axis=1)
        assert np.all(np.abs(r - MEAN_RADIUS) <= 18.0)


def test_the_seed_decides_the_track():
    a, b, c = (make_line(np.random.default_rng(s)) for s in (7, 7, 8))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
