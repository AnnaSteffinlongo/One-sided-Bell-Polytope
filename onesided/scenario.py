"""
Alice's strategies and the conditions of a scenario. Purely combinatorial: nothing here
depends on the state or on Alice's measurements.

Notation (used in all files; the paper's notation in brackets)
  in_A, out_A : Alice's number of settings, and of outcomes for each setting  [m_A, k_x]
  n = out_B   : Bob's number of outcomes  [k_B]
  lambda      : a deterministic strategy of Alice, one outcome per setting; L = out_A^in_A of them
  d_lambda    : (1, [lambda_x = a] for each setting x and a < out_A - 1), length D = 1 + in_A (out_A - 1)
                [d_lambda, Eq. (5); outcomes are numbered from 0 here, from 1 in the paper]
  Dm          : the L x D matrix with rows d_lambda
  Y (dirs)    : a condition, r <= n rows y_1, ..., y_r of length D, the last one 0
                [a facet normal zeta = (z_1, ..., z_{k_B - 1}) of P(q), Eq. (23); the zero row is
                Bob's omitted last outcome]
  best_local  : length L, best_local(lambda) = max_b y_b . d_lambda  [f_lambda(zeta), Eq. (A1)],
                so that q . best_local = h_q(zeta), Eq. (25)
A condition reads  sum_lambda q_lambda best_local(lambda) >= Omega(Y)  [Eq. (29)],
with Omega Bob's best score (quantum.py).
"""

import itertools
import json

import numpy as np


def _canonical_key(Y):
    """
    Canonical form of a condition Y (rows y_b), to recognise copies of the same condition.
    Two Y are the same condition if they differ by
      a. relabelling Bob's outcomes            (permuting the rows)
      b. merging two outcomes with equal y_b   (a repeated row)
      c. adding the same vector z to all y_b   (both sides of the condition change by z.p_A)
      d. a positive common factor.
    Canonical form: rows distinct and sorted, last row (0, ..., 0), no common factor.
    Example (D = 4):    (-1,1,0,1)  (0,1,-1,0)  (-1,1,0,1)  (0,0,0,0)
      a, b: sort, remove repeats  ->  (-1,1,0,1)  (0,0,0,0)   (0,1,-1,0)
      c: subtract the last row    ->  (-1,0,1,1)  (0,-1,1,0)  (0,0,0,0)    (d: no common factor)
    """
    # a, b: sorted distinct rows (not np.unique(Y, axis=0): in numpy 2.4 it leaks ~1.5 KB per call)
    Y = np.array(sorted(set(map(tuple, np.asarray(Y).tolist()))))
    Y = Y - Y[-1]                                  # c: the last (largest) row becomes 0
    Y = Y // max(1, np.gcd.reduce(Y.ravel()))      # d
    return tuple(tuple(int(v) for v in row) for row in Y)


class Condition:
    """One condition  h_q(zeta) = sum_lambda q_lambda best_local(lambda) >= Omega(zeta).
    dirs: the canonical Y (r x D) of the normal zeta; best_local: f_lambda(zeta) of Eq. (A1),
    Bob's best local score if Alice's strategy is lambda, one number per strategy."""

    def __init__(self, dirs, best_local):
        self.dirs = np.asarray(dirs)
        self.best_local = np.asarray(best_local)


class Scenario:
    """Alice's strategies and Dm (rows d_lambda) for in_A settings with out_A outcomes each,
    Bob with n outcomes, and the conditions (from enumeration.py or load)."""

    def __init__(self, in_A, out_A, n):
        self.in_A, self.out_A, self.n = int(in_A), int(out_A), int(n)
        self.strategies = list(itertools.product(range(self.out_A), repeat=self.in_A))
        self.L = len(self.strategies)
        self.D = 1 + self.in_A * (self.out_A - 1)
        self.Dm = self._build_Dm()
        self.conditions = []

    def _build_Dm(self):
        Dm = np.zeros((self.L, self.D), dtype=np.int64)
        for i, lam in enumerate(self.strategies):
            Dm[i, 0] = 1
            col = 1
            for x in range(self.in_A):
                for a in range(self.out_A - 1):
                    Dm[i, col] = int(lam[x] == a)
                    col += 1
        return Dm

    def _is_affine(self, best_local):
        """True if Dm @ vec = best_local for some vec (it is a sum of functions of single
        settings). Then the left-hand side is vec.p_A, fixed by Alice's marginals: a trivial
        condition, skipped (e.g. positivity)."""
        vec, *_ = np.linalg.lstsq(self.Dm, best_local, rcond=None)
        return np.allclose(self.Dm @ vec, best_local, atol=1e-9)

    def save(self, path):
        """Save the scenario and the canonical Y of its conditions as JSON (format in README.md)."""
        data = {"in_A": self.in_A, "out_A": self.out_A, "n": self.n,
                "conditions": [c.dirs.tolist() for c in self.conditions]}    # only Y: best_local is recomputed
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        """Scenario with the conditions saved by save(); best_local is recomputed."""
        with open(path) as f:
            data = json.load(f)
        sc = cls(data["in_A"], data["out_A"], data["n"])
        for Y in data["conditions"]:
            Y = np.array(Y)
            sc.conditions.append(Condition(Y, (sc.Dm @ Y.T).max(axis=1)))
        return sc
