"""Three binary fixtures with a known information floor.

Run before reading any language-model training curve:  python3 benchmark.py
The student is a table of logits, one row per visible input, trained by exact
gradient descent on the expected KL. Standard library only.
"""
import math
from fractions import Fraction

from information import (expected_kl, information_floor, mixture,
                         optimization_error)

HALF = Fraction(1, 2)
YES, NO = {1: Fraction(1)}, {0: Fraction(1)}


def fixtures():
    """name -> (joint, teacher, exact floor in nats)."""
    return {
        # One context determines the answer.
        "fixed context": (
            {("q", "c0"): Fraction(1)},
            {("q", "c0"): YES},
            0.0),
        # Same question, two equiprobable contexts, opposite answers.
        "ambiguous context": (
            {("q", "c0"): HALF, ("q", "c1"): HALF},
            {("q", "c0"): NO, ("q", "c1"): YES},
            math.log(2)),
        # As above, with a key z visible at deployment: x = (q, z).
        "identified context": (
            {(("q", 0), "c0"): HALF, (("q", 1), "c1"): HALF},
            {(("q", 0), "c0"): NO, (("q", 1), "c1"): YES},
            0.0),
    }


def softmax(z):
    top = max(z)
    e = [math.exp(v - top) for v in z]
    s = sum(e)
    return [v / s for v in e]


def train_table(joint, teacher, steps=2000, rate=1.0):
    """Fit q(y | x) = softmax(z_x), y in {0, 1}; d loss / d z_x = p(x)(q - pbar)."""
    pbar = mixture(joint, teacher)
    px = {}
    for (x, _), w in joint.items():
        px[x] = px.get(x, 0) + w
    # start away from the optimum so that training has something to do
    z = {x: [1.0, -1.0] for x in pbar}
    for _ in range(steps):
        for x, row in z.items():
            q = softmax(row)
            for y in (0, 1):
                row[y] -= rate * float(px[x]) * (q[y] - float(pbar[x].get(y, 0)))
    return {x: dict(enumerate(softmax(row))) for x, row in z.items()}


def run(steps=2000, out=print):
    """Return name -> (floor, trained expected KL, optimization error)."""
    results = {}
    for name, (joint, teacher, exact) in fixtures().items():
        student = train_table(joint, teacher, steps=steps)
        floor = information_floor(joint, teacher)
        total = expected_kl(joint, teacher, student)
        error = optimization_error(joint, teacher, student)
        if abs(floor - exact) > 1e-12:
            raise AssertionError(f"{name}: floor {floor}, expected {exact}")
        out(f"{name:20s} floor {floor:.6f}  student KL {total:.6f}  "
            f"above floor {error:.6f}")
        results[name] = (floor, total, error)
    return results


if __name__ == "__main__":
    run()
