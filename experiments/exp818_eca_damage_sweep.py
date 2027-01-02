"""exp818: ECA damage sweep (follow-up to exp817, transfer F x J).

- Linear cliff: rule90/150 damage count at t=127 vs t=128 on W=1023.
- Rule30 damage fraction vs ring width W and time t (cone proportionality).
- Rule110 and low-density background.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp817_eca_damage import run, show


def main():
    rng = random.Random(818)
    for rule in (90, 150):
        for t in (127, 128):
            show(run(rule, 1023, t, 0.5, 50, rng))
    for W in (201, 401, 801, 1601):
        show(run(30, W, 100, 0.5, 1000, rng))
    show(run(30, 1601, 400, 0.5, 500, rng))
    show(run(30, 1601, 100, 0.5, 500, rng))
    show(run(110, 401, 100, 0.5, 2000, rng))
    show(run(30, 401, 100, 0.1, 2000, rng))
    show(run(30, 401, 100, 0.5, 2000, rng))


if __name__ == "__main__":
    main()
