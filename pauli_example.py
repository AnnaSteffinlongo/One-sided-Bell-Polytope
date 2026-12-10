"""
Alice measures three noisy Pauli observables with visibility eta (Eq. (30)), Bob performs any
measurement. Result 1 of the paper: the correlations are local for every state if
eta <= 1/sqrt2, and the maximally entangled state gives nonlocality above.
Run:  python pauli_example.py
"""
import numpy as np
from scipy.optimize import minimize
from onesided import Checker, qubit_povm, pure_state_with_bloch

checker = Checker(in_A=3, out_A=2, out_B=4)               # loads data/3_2_4.json


def alice(eta):
    """Alice's three noisy Pauli measurements, along x, y and z."""
    return [qubit_povm(d, eta) for d in np.eye(3)]


# eta = 0.72 on the maximally entangled state
phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
ans = checker.check(np.outer(phi, phi), alice(0.72))
print("eta = 0.72, maximally entangled state:",
      "local" if ans.local else f"nonlocal, violation {ans.violation:.2e}")

# eta = 1/sqrt2: search for the pure state closest to nonlocal, i.e. with the smallest margin.
# Locality depends on a pure state only through the Bloch vector r of Alice's reduced state
# (Sec. VII), so we minimise the margin over r.
verdicts = []                                    # local or not, for every state tried


def margin(r):
    """Margin of the linear program for the pure state whose reduced state on Alice has Bloch vector r."""
    r = r / max(1, np.linalg.norm(r))            # keep r inside the unit ball
    ans = checker.check(pure_state_with_bloch(r), alice(1 / np.sqrt(2)))
    verdicts.append(ans.local)
    return ans.margin


print("eta = 1/sqrt2: minimising over pure qubit states ...")
rng = np.random.default_rng(0)
best = min((minimize(margin, rng.uniform(-0.5, 0.5, 3), method="Nelder-Mead") for _ in range(3)),
           key=lambda res: res.fun)
r = best.x / max(1, np.linalg.norm(best.x))
found = ("local for all pure states tried" if all(verdicts) else
         f"nonlocal for {verdicts.count(False)} of {len(verdicts)} pure states tried")
print(f"eta = 1/sqrt2: {found}; closest to nonlocal at Bloch vector "
      f"({r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f}) (|r| = {np.linalg.norm(r):.3f})")
