"""Stage 3: what the robot sees.

A bar with 5 sensors sits in front of the robot, across its path. Each sensor
looks at one point of the floor and only answers 1 (I see the tape) or 0.
The 5 answers together are the situation the robot is in.
"""

import numpy as np

from track import on_line

SENSOR_AHEAD = 6.0  # how far in front of the center the bar is
SENSOR_SPACING = 1.5  # distance between two neighboring sensors
# Where each sensor is along the bar: negative is to the robot's left.
SENSOR_OFFSETS = np.array([-2, -1, 0, 1, 2]) * SENSOR_SPACING


def sensor_positions(x, y, angle):
    """The point of the floor each sensor looks at. Shape (5, 2), left to right.

    `x`, `y`, `angle`: where the robot is and where it points, as in `move`.

    Steps:
      1. The middle of the bar is SENSOR_AHEAD in front of the robot:
         front_x = x + SENSOR_AHEAD * cos(angle)
         front_y = y + SENSOR_AHEAD * sin(angle)
      2. From there, each sensor is shifted sideways by its offset.
         The direction "to the robot's right" is (sin(angle), -cos(angle)):
         xs = front_x + SENSOR_OFFSETS * sin(angle)
         ys = front_y - SENSOR_OFFSETS * cos(angle)
      3. Return np.column_stack([xs, ys]): one row per sensor.
    """
    front_x = x + SENSOR_AHEAD * np.cos(angle)
    front_y = y + SENSOR_AHEAD * np.sin(angle)
    xs = front_x + SENSOR_OFFSETS * np.sin(angle)
    ys = front_y - SENSOR_OFFSETS * np.cos(angle)
    return np.column_stack([xs, ys])


def read_sensors(x, y, angle, line):
    """What the 5 sensors answer, left to right: a list like [0, 0, 1, 1, 0].

    Each answer is 1 if that sensor's point is on the tape and 0 if it is not.
    Use `sensor_positions` to get the points and `on_line` to check each one.
    `int(True)` is 1 and `int(False)` is 0.
    """
    readings = []
    for point in sensor_positions(x, y, angle):
        readings.append(int(on_line(point, line)))
    return readings


def situation(readings):
    """Turns the readings into one number: the row of the table in stage 5.

    The readings are read as a binary number, left to right:
    [0, 0, 1, 0, 0] is 4, [0, 0, 0, 1, 1] is 3 and [1, 1, 1, 1, 1] is 31.

    Start with number = 0. For each reading: double the number and add the
    reading. Return the number as an int.
    """
    number = 0
    for reading in readings:
        number = number * 2 + reading
    return number
