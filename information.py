"""Exact information quantities for context distillation on small finite laws.

Standard library only. All values are in nats. The derivation is in
distillation-decomposition.md.

Laws are given as
    joint:   {(x, c): p(x, c)}
    teacher: {(x, c): {y: p_T(y | x, c)}}
    student: {x: {y: q(y | x)}}
"""
import math


def kl(p, q):
    """KL(p || q) for two dicts over outcomes, with 0 log 0 = 0."""
    total = 0.0
    for y, py in p.items():
        if py > 0:
            if q.get(y, 0) <= 0:
                return math.inf
            # a difference of logs: the ratio overflows for a tiny q(y)
            total += float(py) * (math.log(py) - math.log(q[y]))
    return total


def mixture(joint, teacher):
    """pbar(y | x) = sum_c p(c | x) p_T(y | x, c), for every x with p(x) > 0."""
    px, mass = {}, {}
    for (x, c), w in joint.items():
        if w <= 0:
            continue
        px[x] = px.get(x, 0) + w
        row = mass.setdefault(x, {})
        for y, p in teacher[x, c].items():
            row[y] = row.get(y, 0) + w * p
    return {x: {y: m / px[x] for y, m in row.items()} for x, row in mass.items()}


def information_floor(joint, teacher):
    """I_T(Y; C | X): the smallest expected KL any student q(y | x) can reach."""
    pbar = mixture(joint, teacher)
    return sum(float(w) * kl(teacher[x, c], pbar[x])
               for (x, c), w in joint.items() if w > 0)


def expected_kl(joint, teacher, student):
    """E_{X,C} KL(p_T(. | X, C) || q(. | X))."""
    return sum(float(w) * kl(teacher[x, c], student[x])
               for (x, c), w in joint.items() if w > 0)


def optimization_error(joint, teacher, student):
    """E_X KL(pbar(. | X) || q(. | X)): the part above the floor."""
    pbar = mixture(joint, teacher)
    px = {}
    for (x, _), w in joint.items():
        px[x] = px.get(x, 0) + w
    return sum(float(px[x]) * kl(pbar[x], student[x]) for x in pbar)
