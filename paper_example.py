"""
The two examples of Sec. IV of the paper: Alice has three binary settings and Bob four binary
settings. The behaviour of Table II is local, the one of Table IV is nonlocal.
Run:  python paper_example.py

A behaviour is given in Collins-Gisin form (Eq. (5)), with settings and outcomes numbered from 1:
  pA       = (1, p_A(1|1), p_A(1|2), p_A(1|3))                       Alice's marginals
  v1[y-1]  = (p_B(1|y), p(1,1|1,y), p(1,1|2,y), p(1,1|3,y))           one row per setting y of Bob
"""
import numpy as np
from onesided import Scenario, test_locality_given

# the conditions for three binary settings of Alice and two outcomes of Bob, computed once
scenario = Scenario.load("data/3_2_2.json")


def check(pA, v1):
    """Test locality. Bob's second outcome has the vector v_2 = pA - v_1."""
    V = [np.array([v, pA - v]) for v in v1]
    return test_locality_given(scenario, pA, V)


# Table II (Eq. (14))
pA = np.array([1, 0.5, 0.5, 0.6])
v1 = np.array([[0.5, 0.5, 0.3, 0.4],
               [0.5, 0.2, 0.3, 0.3],
               [0.5, 0.1, 0.3, 0.1],
               [0.4, 0.3, 0.1, 0.4]])
res = check(pA, v1)
print("Table II:", "local" if res.local else "nonlocal")

# Table IV: the same, but p(1,1|1,3) = 0 instead of 0.1 (Eq. (16))
v1[2, 1] = 0
res = check(pA, v1)
print("Table IV:", "local" if res.local else f"nonlocal, violation {-res.margin:.3f}")

# Table IV violates more than one Bell inequality. The linear program returns one of the most violated
# (with the weights of its conditions adding up to 1), and when several tie it may return any of them.
# Here it returns the CHSH inequality for x = 1, 3; the paper shows Eq. (22), for x = 1, 2.


# The Bell inequality that Table IV violates, from the dual of the linear program:
#     sum of  w * z . v_b^(y)   <=   mu . pA
# with one term for each condition used (weight w, setting y of Bob) and each outcome b.
terms, mu = res.bell_inequality()
print("  violated Bell inequality:")
for c, w, rows in terms:
    y = res.setting[c]                         # Bob's setting for this condition
    for b, j in enumerate(res.assignment[c]):  # outcome b of Bob uses row j of the condition
        if rows[j].any():                      # rows equal to 0 add nothing
            print(f"    + {w:.2f} * {tuple(rows[j].tolist())} . v_{b + 1}^({y + 1})")
print(f"    <= {tuple(np.round(mu, 3).tolist())} . pA")

# The same inequality in terms of probabilities, all terms on the left, using
#     z . v_b^(y) = z[0] p_B(b|y) + z[1] p(1,b|1,y) + z[2] p(1,b|2,y) + z[3] p(1,b|3,y)
#     mu . pA     = mu[0] + mu[1] p_A(1|1) + mu[2] p_A(1|2) + mu[3] p_A(1|3)
coeffs = {}                                    # probability -> coefficient
for c, w, rows in terms:
    y = res.setting[c] + 1
    for b, j in enumerate(res.assignment[c], start=1):
        names = [f"p_B({b}|{y})", f"p(1,{b}|1,{y})", f"p(1,{b}|2,{y})", f"p(1,{b}|3,{y})"]
        for name, z in zip(names, rows[j]):
            coeffs[name] = coeffs.get(name, 0) + w * z
for name, m in zip(["1", "p_A(1|1)", "p_A(1|2)", "p_A(1|3)"], mu):
    coeffs[name] = coeffs.get(name, 0) - m
coeffs = {name: v for name, v in coeffs.items() if abs(v) > 1e-9}

scale = min(abs(v) for v in coeffs.values())  # common factor: the smallest coefficient
text = ""
for name, v in sorted(coeffs.items(), key=lambda item: item[1] < 0):    # positive terms first
    number = f"{abs(v) / scale:.4g}"
    term = number if name == "1" else (name if number == "1" else f"{number} {name}")
    text += (" - " if v < 0 else " + ") + term
text = text[3:] if text.startswith(" + ") else "-" + text[3:]
# the left-hand side minus the right-hand side above is -margin (duality of the linear program)
print(f"  in terms of probabilities:\n {scale:.4g} * [{text}] <= 0, violation {-res.margin:.3g}")
