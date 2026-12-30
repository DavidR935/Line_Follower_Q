# Line Follower Q

A robot that learns to follow a line with **a table of 96 numbers**. Nobody tells it how: it gets 1 point when the tape is under its middle sensor and −10 when it loses the line. After 30 attempts it follows tracks it has never seen.

Made from scratch with NumPy. No neural network: tabular Q-learning.

![Two trained robots run one lap of a hard track](results/showcase.gif)

## I got what I rewarded

The first trained robot followed every new track, but it never went straight. On every step it turned left or right, even on straight tape. It made sense: I only rewarded keeping the tape under the middle sensor. With the tape in the middle, its table said the three actions were worth almost the same: 20.00, 19.97 and 19.96 in the first robot.

So I added a small bonus for every step in which the robot chooses to go straight, and trained 10 robots with each size of bonus.

| Bonus | 30 attempts: robots that go straight | New tracks completed, worst robot | 100 attempts: robots that go straight | New tracks completed, worst robot |
|---|---|---|---|---|
| 0 | 0 of 10 | 50 of 50 | 0 of 10 | 50 of 50 |
| 0.05 | 1 of 10 | 50 of 50 | 10 of 10 | 50 of 50 |
| **0.2** | 6 of 10 | 49 of 50 | **10 of 10** | **50 of 50** |
| 0.5 | 8 of 10 | 41 of 50 | 10 of 10 | 50 of 50 |
| 1.0 | 10 of 10 | 6 of 50 | 10 of 10 | 43 of 50 |

- **It does what you reward.** Without the bonus none of the 10 robots learns to go straight. With it and 100 attempts all 10 do, in 72% of their steps.
- **Fine preferences take longer than survival.** Following the line takes about 6 attempts. Preferring to go straight takes more: with 30 attempts a bonus of 0.05 convinces 1 robot of 10, and with 100 it convinces all 10. I did not try the numbers in between.
- **Too much bonus breaks it.** With 1.0, going straight is worth as much as staying on the tape. After 30 attempts the worst robot completes 6 of 50 tracks, and even after 100 it does not reach all 50.

The lesson: **the robot learns what you reward, not what you wanted.**

![How many robots learn to go straight, and how many tracks they still complete](results/stage7.png)

The animation at the top is that experiment on a harder track: its tightest curve has a radius of 6 cm, against 26 cm on the tracks the robots trained on. Both start at the same place. The path is orange where the robot went straight and gray where it turned.

| | No bonus | Bonus 0.2 |
|---|---|---|
| Time for one lap | 30.4 s | 25.2 s |
| Steps going straight | 0% | 53% |

Turning is slower than going straight, so the zigzag was costing speed.

The speed is not free. On an even tighter track, with a curve of 4.5 cm, the robots without the bonus finish 80 of 80 laps and the ones with it 66 of 80.

## It learns in about six attempts

![Before, after, and the learning curve](results/stage6.png)

| | Random moves | After 30 attempts |
|---|---|---|
| Steps following the line, of 500 | 37.6 | 500 |
| Attempts that reach the end | 0 of 200 | 50 of 50 new tracks, in all 10 robots |

The original project trained its snake for 3,000 games, so the plan was thousands of attempts. The robot needs so few because its world is small: only 10 of the 32 situations ever show up, and there are 3 actions, so about 30 numbers do all the work. One training is about 10,700 steps, 9 minutes of robot time.

## The robot, up close

![A trained robot on a track it never saw, with its five sensors](results/robot.gif)

There is also a 3D scene of the robot running the hard lap, with what it sees and the row of the table it reads on every step:

[![The 3D scene](results/robot3d.jpg)](results/robot3d.html)

Download [results/robot3d.html](results/robot3d.html) and open it in a browser; it loads three.js from the internet. The wheel separation, the sensor bar, the tape and the speeds are the ones of the simulation. The rest of the robot (wheel size, chassis, battery, board) is an illustration, not a design.

## How it works

**It sees.** Five sensors on a bar in front of the wheels each answer 1 if they are over the tape and 0 if not. The five answers, read as a binary number, are the situation: `00100` is situation 4.

```python
number = 0
for reading in readings:
    number = number * 2 + reading
```

**It decides.** The table has one row per situation and one column per action: turn left, go straight, turn right. 32 × 3 = 96 numbers. The robot takes the biggest number of its row, except when it explores.

```python
if rng.random() < epsilon:
    return rng.integers(table.shape[1])
return best_action(table, s)
```

**It learns.** After every step, one number of the table moves a little toward the reward it just got plus the best it can expect from where it landed.

```python
future = 0 if lost else np.max(table[s2])
target = r + GAMMA * future
table[s, action] += ALPHA * (target - table[s, action])
```

The core of the learning loop is five lines, repeated until the line is lost or 500 steps pass:

```python
action = choose_action(table, s, epsilon, rng)
x, y, angle, readings, r, lost = step(x, y, angle, action, line)
s2 = situation(readings)
update(table, s, action, r, s2, lost)
s = s2
```

## How it was measured

- Every robot trains on the same 4 tracks and is measured, without exploring, on 50 other tracks it never trained on. All tracks come from fixed seeds.
- "Completed" means 500 steps without losing the line, which is 25 seconds of robot time. The line is lost when the middle of the sensor bar is more than 8 cm away from it.
- Every row of the experiment is 10 robots, each trained with its own random numbers. A robot "goes straight" if it does so in more than half of its steps.
- The random robot was measured in 200 attempts on those same 50 tracks.
- The hard track is used only for the first animation and the 3D scene. It was picked as the tightest of the tracks tried that every robot finished.
- The lap times of the table are of one robot of each kind (seed 0), trained with 100 attempts. `hard_check.py` repeats that lap with 10 robots of each kind from 8 starts: all 160 laps are finished, in 30.4 to 30.9 s without the bonus and 25.1 to 25.2 s with it. The tighter track is measured the same way.
- The values of the table for "tape in the middle" are of the first robot of `stage6.py`, after 30 attempts. In the 3D scene the robots have 100 attempts, and the one without the bonus shows 20.00 three times: the difference is smaller than two decimals.
- Everything is a simulation: perfect sensors, no noise, no delay in the motors. I did not try it on a real robot.

## Run it

```powershell
git clone https://github.com/DavidR935/Line_Follower_Q.git
cd Line_Follower_Q
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `.venv\Scripts\python stage4.py` | The robot before learning: random moves |
| `.venv\Scripts\python stage6.py 10` | Trains 10 robots and measures them on 50 new tracks |
| `.venv\Scripts\python stage7.py` | Repeats the whole experiment: 100 robots |
| `.venv\Scripts\python hard_check.py` | Repeats the hard lap with 20 robots, and on a tighter track |
| `.venv\Scripts\python showcase.py` | Makes the animation of the hard track |
| `.venv\Scripts\python animate.py` | Makes the close-up animation |
| `.venv\Scripts\python view3d.py` | Builds the 3D scene |
| `.venv\Scripts\python -m pytest` | Runs the 90 tests |

The programs save what they make in `outputs/`. The files in `results/` are copies of those runs.

## How I built it

I did it in 7 stages to understand every piece: [the whole route](docs/route.md). I wrote the key functions: the distance from a point to a segment and the check of whether a point is on the tape, how the robot moves, the sensors and the situation number, the reward, one step and one whole attempt, the Q-table and its update, the training loop and the measuring, and the bonus of the experiment. I used Claude for the base of the project: the tests, the track generator, the fast version of the distance to the line, the starting position, the drawings and animations, the 3D scene, and a fix to my `train` function when it failed. Claude also ran the first tests of the candidate experiments; I chose which one to do.

The original idea comes from "Project 01: Teach a Snake with zero examples", a post by NEURON. The line follower, its tracks and the experiment with the bonus are new in this project.
