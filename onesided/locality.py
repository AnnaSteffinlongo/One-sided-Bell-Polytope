"""
The linear program in q of Eqs. (13), (26) and (29):

    find q >= 0 with  Dm^T q = pA          (sum_lambda q_lambda d_lambda = p_A, Eq. (7))
    and for every condition c:  T_c . q >= Omega_c      (h_q(zeta) >= Omega(zeta))

with T_c = best_local of condition c. We solve instead

    maximise s  subject to  T_c . q - Omega_c >= s   for all conditions c,

so that local  <=>  s >= 0, and s < 0 means nonlocal.
The dual of this LP gives the violated Bell inequality (LocalityResult.bell_inequality).
"""

import numpy as np
from scipy.optimize import linprog

# Tolerance of HiGHS (set in solve_lp). The LP is the least precise step (the SDPs are
# solved to 1e-8), so this is also the decision threshold: local iff margin >= -LP_TOL.
LP_TOL = 1e-7


class LocalityResult:
    """The solution of the LP: margin s, weights q, and the dual (w, mu)."""

    def __init__(self, local, margin, q, omegas, active, duals, mu, conditions):
        self.local = local          # True / False
        self.margin = margin        # s: local iff s >= -LP_TOL
        self.q = q                  # optimal weights of Alice's strategies
        self.omegas = omegas        # Bob's worst case for each condition
        self.active = active        # True for the conditions with T.q - Omega = margin at the optimum
        self.duals = duals          # dual weights w_c >= 0 of the conditions, sum_c w_c = 1
        self.mu = mu                # dual values of the marginal equations Dm^T q = pA
        self.conditions = conditions

    def bell_inequality(self, tol=LP_TOL):
        """
        The Bell inequality given by the dual of the LP:

            sum_c w_c sum_b y_{c,b} . v_b^(c)  <=  mu . p_A,

        with one setting of Bob for each condition c, whose outcomes b have the vectors
        v_b^(c) of Eq. (5), and p_A Alice's marginals in the same notation. Every local
        behaviour satisfies it: each condition gives sum_b y_{c,b} . v_b^(c) <= T_c . q, and the
        dual constraints give sum_c w_c T_c <= Dm mu. For a nonlocal result the setting of
        Bob attaining Omega_c in each condition (for quantum data,
        QuantumSetup.omega(dirs, want_povm=True)) violates it by -margin (strong duality:
        margin = mu . p_A - sum_c w_c Omega_c).
        Returns (terms, mu): terms is a list of (condition index c, w_c, dirs Y_c) for the
        conditions with w_c > tol (leaving out the others keeps the inequality valid, since
        best_local >= 0).
        """
        terms = [(i, w, self.conditions[i].dirs) for i, w in enumerate(self.duals) if w > tol]
        return terms, self.mu


def solve_lp(best_local_rows, omegas, Dm, pA):
    """
    The LP above with HiGHS. best_local_rows: (C, L), the rows T_c; omegas: (C,), the Omega_c;
    Dm: (L, D), rows d_lambda; pA: (D,). Returns (s, q, duals, mu): the margin s, the
    weights q, and the dual values w_c >= 0 of the conditions and mu of Dm^T q = pA.
    linprog minimises c.x s.t. A_eq.x = b_eq and A_ub.x <= b_ub, so we minimise -s with
    constraints -T.q + s <= -Omega and Dm^T q = pA.
    """

    C, L = best_local_rows.shape
    D = Dm.shape[1]
    # variables: [q_0 .. q_{L-1}, s];  maximise s  <=> minimise -s
    c = np.zeros(L + 1)
    c[-1] = -1
    # T.q - s >= Omega   <=>   -T.q + s <= -Omega
    A_ub = np.hstack([-best_local_rows, np.ones((C, 1))])
    b_ub = -np.asarray(omegas)
    A_eq = np.hstack([Dm.T, np.zeros((D, 1))])
    b_eq = pA
    bounds = [(0, None)] * L + [(None, None)]      # q >= 0, s free

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": LP_TOL,
                           "dual_feasibility_tolerance": LP_TOL})
    if res.status != 0:
        raise RuntimeError("LP failed: " + res.message)
    sol = res.x
    # marginals are derivatives of the minimum (-s) with respect to b_ub and b_eq
    duals = -res.ineqlin.marginals
    mu = -res.eqlin.marginals
    return sol[-1], sol[:L], duals, mu


def _omega_upper_bound(qs, dirs):
    """
    Cheap upper bound on Bob's best score Omega for a condition with r >= 3 outcomes,
    using only eigenvalues (no SDP).

    Why it is an upper bound: by SDP duality Omega = min { tr K : K >= X_b for every b },
    so any Hermitian K with K >= X_b for every b gives tr K >= Omega.
    As in the 2-outcome case, we use, for a chosen outcome b_star,
        K = X_b_star + sum_{b != b_star} [X_b - X_b_star]_+        ([A]_+ = positive part of A)
    K >= X_b_star because the positive parts are >= 0, and for b != b_star
    K >= X_b_star + [X_b - X_b_star]_+ >= X_b_star + (X_b - X_b_star) = X_b.
    We try every b_star and keep the smallest tr K. The bound is often loose, but cheap,
    and enough to avoid many SDPs.
    """
    Xs = [qs.X(y) for y in dirs]
    pos = lambda A: np.clip(np.linalg.eigvalsh(A), 0, None).sum()   # tr [A]_+
    return min(np.trace(Xs[b_star]).real + sum(pos(Xs[b] - Xs[b_star]) for b in range(len(Xs)) if b != b_star)
               for b_star in range(len(Xs)))


def test_locality(scenario, qs, omega_bound=True):
    """
    The LP of Eq. (29): are the correlations of qs local for all measurements of Bob with up
    to scenario.n outcomes? Exact if scenario has the complete list of conditions.
    scenario : Scenario (with conditions computed or loaded)
    qs       : QuantumSetup (state + Alice's POVMs)
    omega_bound : use the cheap upper bound on Omega to skip SDPs (same result). False = compute
               every SDP.
    Returns a LocalityResult.

    The speed-up (when omega_bound=True)
    ------------------------------------
    Every condition needs Bob's best score Omega. For 2 outcomes this is an
    eigenvalue (cheap); for 3+ outcomes it is an SDP (more expensive).
    Many conditions in the LP are far from tight, so we can avoid their SDPs:

      1. Put in the LP only the conditions whose Omega we know exactly
         (at the start: the 2-outcome ones). Solve: weights q, margin s.
      2. For every condition NOT in the LP, compare with the upper bound U:
         if  T.q - U >= s,  then also  T.q - Omega >= s,
         so this condition is satisfied by the current q and cannot change the result.
      3. For the others, compute Omega with the SDP and add them to the LP. Go to 1.
      4. Stop when no condition outside the LP can be violated.

    Same result as with all SDPs: the final q satisfies every condition with margin s (those
    in the LP as constraints, the others by step 2), so the full problem has margin >= s;
    and the LP had only part of the conditions, so s >= the margin of the full problem.
    """
    if len(qs.povms) != scenario.in_A or any(len(p) != scenario.out_A for p in qs.povms):
        raise ValueError(f"Alice's POVMs do not match the scenario: {scenario.in_A} settings "
                         f"with {scenario.out_A} outcomes")
    conds = scenario.conditions

    best_local_rows = np.array([c.best_local for c in conds])
    C = len(conds)
    omegas = np.zeros(C)              # exact Omega, or the upper bound if not computed
    exact = np.zeros(C, dtype=bool)   # True if omegas[i] is the exact value
    for i, c in enumerate(conds):
        if len(c.dirs) <= 2 or not omega_bound:
            omegas[i] = qs.omega(c.dirs)
            exact[i] = True
        else:
            omegas[i] = _omega_upper_bound(qs, c.dirs)

    while True:
        in_lp = exact.copy()                                       # step 1
        s, q, duals, mu = solve_lp(best_local_rows[in_lp], omegas[in_lp], scenario.Dm, qs.pA)
        lhs = best_local_rows @ q
        toadd = np.where(~exact & (lhs - omegas < s))[0]          # step 2
        if len(toadd) == 0:
            break                                                  # step 4
        for i in toadd:                                             # step 3
            omegas[i] = qs.omega(conds[i].dirs)
            exact[i] = True

    full_duals = np.zeros(C)
    full_duals[in_lp] = duals
    active = best_local_rows @ q - omegas - s < LP_TOL
    return LocalityResult(s >= -LP_TOL, s, q, omegas, active, full_duals, mu, conds)


def test_locality_given(scenario, pA, V):
    """
    The LP of Eq. (26) for given correlations, with the list of conditions of scenario.
    pA : Alice's marginals, length D (Eq. (5))
    V  : list over Bob's settings y of k_y x D arrays, with rows v_b^(y) for all k_y outcomes
         in Collins-Gisin form (Eq. (5); the last one is v_k = pA - sum_{b<k} v_b).
         Needs k_y <= scenario.n.
    The stored lists keep one condition per class of normals related by relabelling or merging
    Bob's outcomes. With Bob's settings fixed, this closure is taken explicitly: for a
    condition with rows z_1..z_r the left-hand side (in place of Omega) is
        max_y  sum_b  max_j  z_j . v_b^(y),
    with each outcome b assigned to its best row j. Every assignment gives a valid condition,
    and every normal of the full list is an assignment up to a common shift of the rows and a
    positive factor, so the verdict is the same as with the full list (for no-signalling
    correlations, which satisfy the trivial conditions left out of the stored lists).
    Returns a LocalityResult with the left-hand sides as omegas and two extra attributes:
    setting[c], the maximising y, and assignment[c], the array b -> j, for each condition c.
    The Bell inequality of bell_inequality() then reads
        sum_c w_c sum_b z_{c, j_c(b)} . v_b^(y_c)  <=  mu . p_A.
    """
    V = [np.asarray(v, dtype=float) for v in V]
    if any(v.ndim != 2 or v.shape[0] > scenario.n or v.shape[1] != scenario.D for v in V):
        raise ValueError(f"each setting of Bob needs at most {scenario.n} rows of length {scenario.D}")
    if not all(np.allclose(v.sum(axis=0), pA, rtol=0, atol=1e-9) for v in V):
        raise ValueError("sum_b v_b^(y) must equal pA for every setting y (no-signalling)")
    conds = scenario.conditions
    best_local_rows = np.array([c.best_local for c in conds])
    C = len(conds)
    omegas = np.zeros(C)
    setting = np.zeros(C, dtype=int)
    assignment = []
    for i, c in enumerate(conds):
        scores = [c.dirs @ v.T for v in V]                # scores[y][j, b] = z_j . v_b^(y)
        totals = [m.max(axis=0).sum() for m in scores]
        y = int(np.argmax(totals))
        omegas[i], setting[i] = totals[y], y
        assignment.append(scores[y].argmax(axis=0))

    s, q, duals, mu = solve_lp(best_local_rows, omegas, scenario.Dm, pA)
    active = best_local_rows @ q - omegas - s < LP_TOL
    res = LocalityResult(s >= -LP_TOL, s, q, omegas, active, duals, mu, conds)
    res.setting, res.assignment = setting, assignment
    return res
