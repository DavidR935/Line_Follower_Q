"""Shows the update line at work on a tiny table. Usage: python stage5.py

First it prints three updates worked out by hand on a table with 2 situations.
Then it draws what happens to one number when the same good step is repeated
again and again, with three values of ALPHA.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import qtable
from qtable import ALPHA, GAMMA, new_table, update

ACTION_NAMES = ["left", "straight", "right"]


def show(table):
    print(f"{'':>14}" + "".join(f"{name:>10}" for name in ACTION_NAMES))
    for s, row in enumerate(table):
        print(f"  situation {s} " + "".join(f"{value:>10.3f}" for value in row))
    print()


def repeat_one_step(alpha, times=600):
    """One number, corrected `times` times with the same step: reward 1, same situation."""
    original = qtable.ALPHA
    qtable.ALPHA = alpha
    table = np.zeros((1, 3))
    values = [0.0]
    for _ in range(times):
        update(table, 0, 1, 1.0, 0, False)
        values.append(table[0, 1])
    qtable.ALPHA = original
    return values


if __name__ == "__main__":
    table = new_table(2, 3)
    print("The robot knows nothing:")
    show(table)

    update(table, 0, 1, 1.0, 1, False)
    print("In situation 0 it went straight, got 1 and ended in situation 1:")
    show(table)

    update(table, 1, 1, 1.0, 0, False)
    print("In situation 1 it went straight, got 1 and ended in situation 0:")
    show(table)

    update(table, 0, 2, -10.0, 1, True)
    print("In situation 0 it turned right and lost the line (-10):")
    show(table)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for alpha, color in [(0.5, "#c98a00"), (ALPHA, "#d1450c"), (0.02, "#2a6fb0")]:
        label = f"ALPHA = {alpha:g}" + ("  (ours)" if alpha == ALPHA else "")
        ax.plot(repeat_one_step(alpha), color=color, linewidth=2, label=label)
    limit = 1 / (1 - GAMMA)
    ax.axhline(limit, color="#8c8878", linestyle="--", linewidth=1)
    ax.text(0, limit + 0.4, f"1 / (1 - GAMMA) = {limit:g}", color="#6b6759")
    ax.set_xlabel("times the same good step was repeated")
    ax.set_ylabel("the number in the table")
    ax.set_title("One number of the table, corrected again and again (reward 1 each time)")
    ax.legend(loc="center right")

    output = Path(__file__).parent / "outputs" / "stage5.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Image saved to {output}")
    plt.show()
