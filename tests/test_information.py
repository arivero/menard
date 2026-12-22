"""The decomposition, checked exactly. Needs only pytest and the standard library.

A KL between rational laws is a rational combination of logarithms of
integers. Writing it over log(primes) gives a unique exact form, so both sides
of the identity are compared with ==.
"""
import itertools
import math
import random
from collections import Counter
from fractions import Fraction

import pytest

import benchmark
import information
from information import (expected_kl, information_floor, mixture,
                         optimization_error)


def primes(n):
    out, d = Counter(), 2
    while d * d <= n:
        while n % d == 0:
            out[d] += 1
            n //= d
        d += 1
    if n > 1:
        out[n] += 1
    return out


def add(total, weight, ratio):
    """total += weight * log(ratio), exactly."""
    for p, k in primes(ratio.numerator).items():
        total[p] = total.get(p, 0) + weight * k
    for p, k in primes(ratio.denominator).items():
        total[p] = total.get(p, 0) - weight * k


def clean(total):
    return {p: v for p, v in total.items() if v}


def value(total):
    return sum(float(v) * math.log(p) for p, v in total.items())


def law(rng, outcomes, zeros=False):
    w = [rng.randint(0 if zeros else 1, 6) for _ in outcomes]
    if not sum(w):
        w[0] = 1
    return {y: Fraction(v, sum(w)) for y, v in zip(outcomes, w)}


def random_case(seed):
    rng = random.Random(seed)
    xs, cs, ys = range(rng.randint(1, 3)), range(rng.randint(1, 3)), range(3)
    joint = law(rng, list(itertools.product(xs, cs)))
    teacher = {k: law(rng, ys, zeros=True) for k in joint}
    student = {x: law(rng, ys) for x in xs}
    return joint, teacher, student


def exact_sides(joint, teacher, student):
    """(lhs, floor, gap) computed from p(x, c, y) without using information.py."""
    pxcy = {(x, c, y): joint[x, c] * p
            for (x, c), row in teacher.items() for y, p in row.items() if p}
    px, pxc, pxy = Counter(), Counter(), Counter()
    for (x, c, y), w in pxcy.items():
        px[x] += w
        pxc[x, c] += w
        pxy[x, y] += w
    lhs, floor, gap = {}, {}, {}
    for (x, c, y), w in pxcy.items():
        add(lhs, w, teacher[x, c][y] / student[x][y])
        # I(Y;C|X) = sum p(x,c,y) log p(x) p(x,c,y) / (p(x,c) p(x,y))
        add(floor, w, px[x] * w / (pxc[x, c] * pxy[x, y]))
    for (x, y), w in pxy.items():
        add(gap, w, w / px[x] / student[x][y])
    return clean(lhs), clean(floor), clean(gap)


@pytest.mark.parametrize("seed", range(200))
def test_decomposition_is_exact(seed):
    joint, teacher, student = random_case(seed)
    lhs, floor, gap = exact_sides(joint, teacher, student)
    total = dict(floor)
    for p, v in gap.items():
        total[p] = total.get(p, 0) + v
    assert lhs == clean(total)
    assert expected_kl(joint, teacher, student) == pytest.approx(value(lhs), abs=1e-12)
    assert information_floor(joint, teacher) == pytest.approx(value(floor), abs=1e-12)
    assert optimization_error(joint, teacher, student) == pytest.approx(value(gap), abs=1e-12)


@pytest.mark.parametrize("seed", range(30))
def test_no_student_on_a_grid_beats_the_floor(seed):
    rng = random.Random(seed)
    joint = law(rng, [(0, 0), (0, 1)])
    teacher = {k: law(rng, range(2), zeros=True) for k in joint}
    grid = [{0: {0: k / 1000, 1: 1 - k / 1000}} for k in range(1, 1000)]
    best = min(grid, key=lambda q: expected_kl(joint, teacher, q))
    floor = information_floor(joint, teacher)
    assert floor - 1e-12 <= expected_kl(joint, teacher, best) <= floor + 1e-3
    assert best[0][0] == pytest.approx(float(mixture(joint, teacher)[0].get(0, 0)),
                                       abs=1e-3)


def test_chain_rule_needs_the_posterior_after_the_prefix():
    # two contexts, answers of two bits
    joint = {("x", 0): Fraction(1, 3), ("x", 1): Fraction(2, 3)}
    first = {0: Fraction(3, 4), 1: Fraction(1, 4)}
    second = {0: {0: Fraction(4, 5), 1: Fraction(2, 5)},
              1: {0: Fraction(1, 7), 1: Fraction(1, 2)}}
    seq = {("x", c): {} for c in (0, 1)}
    for c in (0, 1):
        for a in (0, 1):
            pa = first[a] if c == 0 else 1 - first[a]
            seq["x", c][a, 0] = pa * second[c][a]
            seq["x", c][a, 1] = pa * (1 - second[c][a])
    total = information_floor(joint, seq)

    def chain(use_posterior):
        marg = {k: {a: v[a, 0] + v[a, 1] for a in (0, 1)} for k, v in seq.items()}
        out = information_floor(joint, marg)
        for a in (0, 1):
            pa = sum(joint[k] * marg[k][a] for k in joint)
            post = ({k: joint[k] * marg[k][a] / pa for k in joint}
                    if use_posterior else joint)
            cond = {("x", c): {b: seq["x", c][a, b] / marg["x", c][a]
                               for b in (0, 1)} for c in (0, 1)}
            out += float(pa) * information_floor(post, cond)
        return out

    assert chain(True) == pytest.approx(total, abs=1e-12)
    assert abs(chain(False) - total) > 1e-3


def test_kl_with_a_tiny_student_probability_is_finite():
    got = information.kl({0: 0.5, 1: 0.5}, {0: 1e-320, 1: 1.0})
    assert got == pytest.approx(math.log(0.5) - 0.5 * math.log(1e-320))


def test_three_fixtures():
    results = benchmark.run(out=lambda line: None)
    floors = {name: r[0] for name, r in results.items()}
    assert floors == {"fixed context": 0.0,
                      "ambiguous context": pytest.approx(math.log(2)),
                      "identified context": 0.0}
    for floor, total, error in results.values():
        assert total == pytest.approx(floor + error, abs=1e-12)
        assert 0 <= error < 1e-3
    joint, teacher, _ = benchmark.fixtures()["ambiguous context"]
    assert mixture(joint, teacher)["q"] == {0: Fraction(1, 2), 1: Fraction(1, 2)}
    # an untrained student shows optimization error on top of the floor
    skew = {"q": {0: 0.9, 1: 0.1}}
    assert optimization_error(joint, teacher, skew) > 0.5
