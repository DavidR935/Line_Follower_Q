# Project route

**Goal:** understand and build a line-following robot that learns by itself with a Q-table, and publish it with results from our own runs.

**How we work:** one stage at a time. In each stage: understand the idea, see a worked example with numbers, write the key piece, run the test, look at the result and explain it in our own words. Each stage ends in a commit.

## What it is

A simulated robot with two wheels and a bar of 5 sensors. Each sensor only answers "I see the line" or "I don't". The robot starts by moving at random and loses the line in a few steps. After thousands of attempts it follows the line on tracks it has never seen.

It learns with tabular Q-learning: a table with one row per situation and one column per action. No neural network.

## Decisions

- Python with NumPy; Matplotlib only for drawing; pytest for the checks.
- Distances in centimeters. The track is a closed line: a circle of radius 60 plus three waves. The tape is 2 cm wide.
- The robot has two wheels 10 cm apart and no steering: it turns by spinning one wheel faster than the other. Speeds are in cm per second and one step lasts 0.05 seconds.
- The robot sees 5 sensors of 0 or 1, so at most 32 situations. The bar is 6 cm in front of the center and the sensors are 1.5 cm apart.
- The 5 readings are read as a binary number, left to right, and that number is the situation: 00100 is situation 4.
- The robot has 3 actions, as (left wheel, right wheel) in cm per second: turn left (8, 20), go straight (20, 20) and turn right (20, 8).
- Reward for each step: 1 if the middle sensor sees the tape, 0 if it does not, and -10 if the line is lost.
- The line is lost when the middle of the bar is more than 8 cm from it. An attempt ends there, or after 500 steps.
- Every attempt starts on the tape, up to 1.5 cm to one side and turned up to 0.2 radians.
- The table has 32 rows (situations) and 3 columns (actions) and starts full of zeros. After every step one number is corrected with ALPHA = 0.1 and GAMMA = 0.95. When the line is lost, the future counts as 0.
- It is trained on 4 tracks and measured on 50 different ones, without exploring.
- A training is 30 attempts. Exploring starts at 1 (everything at random), goes down in a straight line during the first 60% of the attempts and stays at 0.01. We chose 30 after seeing that the robot already follows the line after about 6.
- Our own experiment is a bonus for going straight. The trained robot of stage 6 follows the line but never goes straight, so we add a small extra reward every time it chooses that action and measure what changes. The first idea was to compare 3 sensors, 5 sensors and 5 with memory of the last side; a test run showed that all three follow almost every track, so there was nothing to compare.
- We publish the numbers that come out of this code, with fixed seeds.
- Reward values, speeds and the number of attempts are decided in their own stage and written here when they are.

## Stages

| # | Key piece | Checked with |
|---|---|---|
| 1 | The line: `distance_to_segment(p, a, b)` and `on_line(p, line)` | Points with a known answer, and a drawing |
| 2 | The robot: two wheels, moving forward and turning | Equal wheels go straight; different wheels turn |
| 3 | The sensors: 5 readings of 0 or 1, turned into a situation number | A case with a known reading |
| 4 | The attempt: reward, when the line is lost, and the random robot as a starting point | How many steps it lasts without learning |
| 5 | The Q-table: explore or exploit, and the update line | A 2-situation table worked out by hand |
| 6 | Train and measure: learning curve and new tracks | Several seeds, tracks it has not seen |
| 7 | Our own experiment, the animation and the final README | A bonus for going straight: five sizes, with 30 and with 100 attempts |

Optional extra: export the table to a `.h` file to load it on a real ESP32.

## Out of scope

The physical robot, crossing lines, variable speed and neural networks.
