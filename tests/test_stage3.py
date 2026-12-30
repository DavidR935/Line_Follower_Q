import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from sensors import SENSOR_AHEAD, SENSOR_SPACING, read_sensors, sensor_positions, situation
from track import make_line

# A big square of tape. Its bottom side runs along y = 0, from x = 0 to x = 100.
SQUARE = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])


def test_bar_when_the_robot_points_right():
    # Pointing right, the robot's left is up (+y): the first sensor is the highest.
    points = sensor_positions(0.0, 0.0, 0.0)
    assert points.shape == (5, 2)
    np.testing.assert_allclose(points, [[6, 3], [6, 1.5], [6, 0], [6, -1.5], [6, -3]], atol=1e-12)


def test_bar_when_the_robot_points_up():
    # Pointing up, the robot's left is -x: the first sensor has the smallest x.
    points = sensor_positions(10.0, 20.0, np.pi / 2)
    np.testing.assert_allclose(points, [[7, 26], [8.5, 26], [10, 26], [11.5, 26], [13, 26]], atol=1e-12)


def test_bar_keeps_its_shape_at_any_angle():
    for angle in np.linspace(0, 2 * np.pi, 13):
        points = sensor_positions(4.0, -2.0, angle)
        assert np.isclose(np.linalg.norm(points[2] - [4.0, -2.0]), SENSOR_AHEAD)
        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        assert np.allclose(gaps, SENSOR_SPACING)


def test_centered_on_the_tape_only_the_middle_sensor_sees_it():
    assert list(read_sensors(20.0, 0.0, 0.0, SQUARE)) == [0, 0, 1, 0, 0]


def test_tape_to_the_left_lights_a_left_sensor():
    # The robot is 1.5 cm below the tape and points right: the tape is on its left.
    assert list(read_sensors(20.0, -1.5, 0.0, SQUARE)) == [0, 1, 0, 0, 0]


def test_tape_between_two_sensors_lights_both():
    assert list(read_sensors(20.0, 0.75, 0.0, SQUARE)) == [0, 0, 1, 1, 0]


def test_far_from_the_tape_sees_nothing():
    assert list(read_sensors(50.0, 50.0, 0.0, SQUARE)) == [0, 0, 0, 0, 0]


def test_readings_are_five_plain_zeros_and_ones():
    readings = read_sensors(20.0, 0.75, 0.0, SQUARE)
    assert len(readings) == 5
    assert all(isinstance(r, (int, np.integer)) and not isinstance(r, (bool, np.bool_)) for r in readings)


def test_on_a_real_track_the_middle_sensor_sees_the_tape():
    line = make_line(np.random.default_rng(0))
    for i in (0, 75, 150, 225):
        x, y = line[i]
        dx, dy = line[(i + 1) % len(line)] - line[i]
        readings = read_sensors(x, y, np.arctan2(dy, dx), line)
        assert readings[2] == 1


def test_situation_reads_binary_left_to_right():
    assert situation([0, 0, 0, 0, 0]) == 0
    assert situation([0, 0, 0, 0, 1]) == 1
    assert situation([0, 0, 0, 1, 1]) == 3
    assert situation([0, 0, 1, 0, 0]) == 4
    assert situation([1, 0, 0, 0, 0]) == 16
    assert situation([1, 1, 1, 1, 1]) == 31


def test_every_reading_gets_its_own_number():
    numbers = {situation(list(bits)) for bits in product([0, 1], repeat=5)}
    assert numbers == set(range(32))


def test_situation_works_with_other_bar_sizes():
    assert situation([1, 0, 1]) == 5
    assert situation([1, 1, 1]) == 7


def test_situation_is_a_plain_int():
    assert isinstance(situation([0, 0, 1, 0, 0]), int)
    assert isinstance(situation(read_sensors(20.0, 0.0, 0.0, SQUARE)), (int, np.integer))
