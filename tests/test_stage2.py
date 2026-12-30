import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from robot import DT, WHEEL_BASE, move


def test_equal_wheels_go_straight():
    x, y, angle = move(0.0, 0.0, 0.0, 20.0, 20.0, dt=0.1)
    assert np.allclose([x, y, angle], [2.0, 0.0, 0.0])


def test_it_moves_where_it_points():
    # Pointing up (π/2): only y changes.
    x, y, angle = move(3.0, 4.0, np.pi / 2, 20.0, 20.0, dt=0.1)
    assert np.allclose([x, y, angle], [3.0, 6.0, np.pi / 2])


def test_forward_speed_is_the_average_of_the_wheels():
    x, y, _ = move(0.0, 0.0, 0.0, 10.0, 30.0, dt=0.1)
    assert np.allclose([x, y], [2.0, 0.0])


def test_right_wheel_faster_turns_left():
    _, _, angle = move(0.0, 0.0, 0.0, 10.0, 30.0, dt=0.1)
    assert np.isclose(angle, 20.0 / WHEEL_BASE * 0.1)
    assert angle > 0


def test_left_wheel_faster_turns_right():
    _, _, angle = move(0.0, 0.0, 0.0, 30.0, 10.0, dt=0.1)
    assert np.isclose(angle, -20.0 / WHEEL_BASE * 0.1)


def test_opposite_wheels_spin_in_place():
    x, y, angle = move(5.0, 5.0, 1.0, -10.0, 10.0, dt=0.1)
    assert np.allclose([x, y], [5.0, 5.0])
    assert np.isclose(angle, 1.0 + 20.0 / WHEEL_BASE * 0.1)


def test_stopped_wheels_do_not_move_it():
    assert np.allclose(move(1.0, 2.0, 0.5, 0.0, 0.0), [1.0, 2.0, 0.5])


def test_the_default_step_is_dt():
    x, _, _ = move(0.0, 0.0, 0.0, 20.0, 20.0)
    assert np.isclose(x, 20.0 * DT)


def test_constant_wheels_draw_a_circle_and_come_back():
    # 100 steps that add up to one full turn end where they started.
    steps, dt = 100, 0.1
    turn = 2 * np.pi / (steps * dt)  # radians per second
    left = 20.0 - turn * WHEEL_BASE / 2
    right = 20.0 + turn * WHEEL_BASE / 2
    x, y, angle = 0.0, 0.0, 0.0
    farthest = 0.0
    for _ in range(steps):
        x, y, angle = move(x, y, angle, left, right, dt=dt)
        farthest = max(farthest, np.hypot(x, y))
    assert np.allclose([x, y], [0.0, 0.0], atol=1e-9)
    assert np.isclose(angle, 2 * np.pi)
    # The far side of the circle is one diameter away: 2 * speed / turn.
    assert np.isclose(farthest, 2 * 20.0 / turn, rtol=0.01)
