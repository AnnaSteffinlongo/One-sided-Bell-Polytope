"""
Cutting planes, for scenarios whose complete list of conditions cannot be enumerated. This
is an additional method, not described in the paper.

1. Start from the CH conditions (the pair conditions of Eq. (31)) for every pair of settings
   and solve the LP -> q.
2. Add the known conditions that q violates (the pool: cuts saved by past runs, the complete
   list with fewer outcomes of Bob). If there are none, search for new facets violated by q
   (a seesaw, find_cuts) and add them. Repeat.

Margin < 0: nonlocal, and this is a proof (every condition used is valid).
No violated facet found: probably local, but NOT a proof (the search is a heuristic).
"""

import itertools
import json
import os
import time
import warnings

import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.optimize import linprog
from scipy.sparse import bmat, csr_matrix, identity

from .scenario import Scenario, Condition, _canonical_key
from .locality import solve_lp, LocalityResult, _omega_upper_bound, LP_TOL
from .enumeration import complete_path


def dir_from_F(Dm, F):
    """Integer direction y with Dm @ y = F, for an integer F that is a sum of functions of
    single settings, F(lambda) = c + sum_x g_x(lambda_x) (then y is integer too)."""
    y = np.rint(np.linalg.lstsq(Dm, F, rcond=None)[0]).astype(np.int64)
    assert np.array_equal(Dm @ y, F), "F is not a sum of functions of single settings"
    return y


def ch_conditions(scenario):
    """The starting conditions: CH (pair conditions, Eq. (31)) for every pair of settings x, x'
    and outcomes a, a' of Alice,
    with Bob's 2-outcome measurement {E, 1 - E}:
        q(lambda_x = a, lambda_x' = a') >= max_E [P(a,E|x) + P(a',E|x') - P(E)].
    Bob's answer 0 scores F = [lambda_x = a] + [lambda_x' = a'] - 1, his answer 1 scores 0.
    C(in_A, 2) out_A^2 of them (fewer for out_A = 2: there "not a" is a single outcome, and
    (a, a') and (not a, not a') give the same condition)."""
    strat = np.array(scenario.strategies)
    found = {}
    for x, xp in itertools.combinations(range(scenario.in_A), 2):
        for a in range(scenario.out_A):
            for ap in range(scenario.out_A):
                F = (strat[:, x] == a).astype(int) + (strat[:, xp] == ap).astype(int) - 1
                y = dir_from_F(scenario.Dm, F)
                key = _canonical_key(np.array([y, np.zeros_like(y)]))
                Y = np.array(key)
                found[key] = Condition(Y, (scenario.Dm @ Y.T).max(axis=1))
    return list(found.values())


def _random_povm(d, n, rng):
    """Random rank-one POVM with n outcomes on C^d (projective if n == d)."""
    G = rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))
    S = sum(np.outer(g, g.conj()) for g in G)
    Sm = fractional_matrix_power(S, -0.5)              # S^(-1/2), so that the elements add up to 1
    return [Sm @ np.outer(g, g.conj()) @ Sm for g in G]


def facet_lp(Dm, q, V):
    """
    Find the facet of P(q) through which the segment from its centre c_b = pA/n to Bob's
    data V = (v_1..v_n) leaves the polytope:
        min  q.t - sum_b y_b.c_b   s.t.  t_lambda >= y_b . d_lambda, t >= 0  (y_n = 0),
                                         sum_b y_b.(v_b - c_b) = 1.
    The optimal value is the fraction of the segment inside P(q) (< 1 iff V is outside); only
    the direction is used. The simplex returns a vertex, i.e. an extreme ray of the cone C: a
    facet. Returns its normal Y, shape (n, D), or None if the LP fails.
    """
    L, D = Dm.shape
    n = len(V)
    pA = Dm.T @ q
    center = pA / n
    # the variables are [y_1, ..., y_{n-1}, t]  (y_n = 0)
    coeff = np.concatenate([np.tile(-center, n - 1), q])                        # -sum_b y_b.c_b + q.t
    # t_lam - Dm y_b >= 0   <=>   Dm y_b - t_lam <= 0, one block of rows per b. Stored sparse:
    # each row has only D + 1 nonzero entries (a dense matrix would be (n-1)L x ((n-1)D + L))
    A_ub = bmat([[csr_matrix(Dm) if c == b else None for c in range(n - 1)] + [-identity(L)]
                 for b in range(n - 1)], format="csr")
    A_eq = [np.concatenate([V[b] - center for b in range(n - 1)] + [np.zeros(L)])]   # one row: sum_b y_b.(v_b - c_b)
    bounds = [(None, None)] * ((n - 1) * D) + [(0, None)] * L
    res = linprog(coeff, A_ub=A_ub, b_ub=np.zeros(A_ub.shape[0]), A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs-ds",
                  options={"primal_feasibility_tolerance": LP_TOL,
                           "dual_feasibility_tolerance": LP_TOL})
    if res.status != 0:
        return None
    Y = np.zeros((n, D))
    Y[: n - 1] = res.x[: (n - 1) * D].reshape(n - 1, D)
    return Y


def integer_condition(Dm, Y, max_den=10000):
    """A cut Y found by facet_lp (floats) as an exact integer condition in canonical form.
    Returns (canonical key, Condition), or None if Y is not made of fractions with small
    denominators (this should not happen: a cut is an integer facet normal, rescaled)."""
    Y = Y - Y[-1]
    Y = Y / np.abs(Y).max()                            # entries between -1 and 1
    for m in range(1, max_den + 1):
        ints = np.rint(m * Y)
        if np.allclose(ints, m * Y, rtol=0, atol=m * LP_TOL):
            break
    else:
        return None
    key = _canonical_key(ints.astype(np.int64))
    dirs = np.array(key)
    return key, Condition(dirs, (Dm @ dirs.T).max(axis=1))


def find_cuts(Dm, q, qs, n, rng, restarts=10, iters=15):
    """
    Seesaw from `restarts` random POVMs of Bob with n outcomes:
        Bob's POVM -> its facet (facet_lp) -> Bob's best POVM for that facet (SDP) -> ...
    Returns the normals Y of the violated facets found, at most one per start.
    """
    found = []
    for _ in range(restarts):
        B = _random_povm(qs.dB, n, rng)
        for _ in range(iters):
            Y = facet_lp(Dm, q, qs.bob_data(B))
            if Y is None:
                break
            omega, B = qs.omega(Y, want_povm=True)
            gap = q @ (Dm @ Y.T).max(axis=1) - omega
            if gap < -LP_TOL:
                found.append(Y)
                break
    return found


def test_locality_cutting_planes(scenario, qs, pool=(), search=True, data_dir=None, max_iter=200,
                                 time_limit=None, max_memory_gb=None, restarts=10, iters=15, seed=0,
                                 verbose=False):
    """
    Cutting planes with Bob having n = scenario.n outcomes (the search uses all n; conditions with
    fewer outcomes are among the facets it finds).
    pool   : known valid conditions (saved cuts, the complete list with fewer outcomes of
             Bob). They are not put in the LP: each round the violated ones are added. For
             3+ outcomes the cheap upper bound on Omega is used first, the SDP only if the
             condition might be violated (as in test_locality).
    search : False = only the pool, no seesaw ("nonlocal" is still a proof).
    data_dir : if given, the new cuts are added to the pool file there as soon as they are found.
    time_limit : seconds; then stop with 'time limit reached' (not a proof) unless nonlocal by then.
    max_memory_gb : memory (RSS) of this process; above it, stop with 'memory limit reached' (not
             a proof). Checked once per round, like time_limit.
    Returns (LocalityResult, status, new cuts found by the search); status is one of
    'nonlocal (certified)', 'no violation found', 'no violation in known conditions',
    'time limit (... s) reached', 'memory limit (... GB) reached', 'max_iter (...) reached'.
    """
    rng = np.random.default_rng(seed)
    n, Dm = scenario.n, scenario.Dm
    pool = [c for c in pool if len(c.dirs) <= n]
    pool_best_local = np.array([c.best_local for c in pool]).reshape(len(pool), Dm.shape[0])
    # pool_omega_bound[i] >= Omega of pool condition i, and equal to it where pool_exact[i]:
    # exact for <= 2 outcomes (eigenvalues), the cheap bound U for 3+ outcomes until the SDP
    # is computed (only if the condition might be violated)
    pool_exact = np.array([len(c.dirs) <= 2 for c in pool], dtype=bool)
    pool_omega_bound = np.array([qs.omega(c.dirs) if e else _omega_upper_bound(qs, c.dirs)
                                 for c, e in zip(pool, pool_exact)])
    pool_used = np.zeros(len(pool), dtype=bool)
    # the LP starts with the CH conditions; the pool conditions are added when q violates them
    conds = ch_conditions(scenario)
    omegas = [qs.omega(c.dirs) for c in conds]
    new_cuts = []
    t0 = time.time()
    # every exit is right after an LP, so the result (q, margin, duals) is that of all of conds
    for it in itertools.count():
        best_local_rows = np.array([c.best_local for c in conds])
        s, q, duals, mu = solve_lp(best_local_rows, np.array(omegas), Dm, qs.pA)
        if verbose:
            print(f"iter {it}: {len(conds)} conditions, margin {s:+.3e}")
        if s < -LP_TOL:
            status = "nonlocal (certified)"
            break
        if it == max_iter:
            status = f"max_iter ({max_iter}) reached"
            break
        if time_limit is not None and time.time() - t0 > time_limit:
            status = f"time limit ({time_limit} s) reached"
            break
        # RSS of this process: second number of /proc/self/statm, in pages
        rss_gb = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
        if max_memory_gb is not None and rss_gb > max_memory_gb:
            status = f"memory limit ({max_memory_gb} GB) reached"
            break

        gaps = pool_best_local @ q - pool_omega_bound
        # no SDP yet, but the cheap bound says it might be violated: compute the SDP and update
        # pool_omega_bound (the conditions already in the LP always have their SDP)
        for i in np.where(~pool_exact & (gaps < -LP_TOL))[0]:
            pool_omega_bound[i] = qs.omega(pool[i].dirs)
            pool_exact[i] = True
        gaps = pool_best_local @ q - pool_omega_bound
        gaps[pool_used] = np.inf
        viol = np.where(gaps < -LP_TOL)[0]
        if len(viol):
            for i in viol:
                pool_used[i] = True
                conds.append(pool[i])
                omegas.append(pool_omega_bound[i])
            continue
        if not search:
            status = "no violation in known conditions"
            break

        # 2. search for new violated facets
        found = find_cuts(Dm, q, qs, n, rng, restarts, iters)
        if not found:
            status = "no violation found"
            break
        seen = set()                               # the same cut can be found from two starts
        round_cuts = []
        for Y in found:                            # at most one per random start
            ic = integer_condition(Dm, Y)
            if ic is None:
                warnings.warn("a cut could not be written with integers: used as floats, not saved")
                c = Condition(Y, (Dm @ Y.T).max(axis=1))
            else:
                key, c = ic
                if key in seen:
                    continue
                seen.add(key)
                round_cuts.append(c)
            conds.append(c)
            omegas.append(qs.omega(c.dirs))
        new_cuts += round_cuts
        if data_dir is not None and round_cuts:    # saved right away: an interrupted check loses nothing
            save_to_pool(scenario.in_A, scenario.out_A, round_cuts, data_dir)

    best_local_rows = np.array([c.best_local for c in conds])
    active = best_local_rows @ q - np.array(omegas) - s < LP_TOL
    res = LocalityResult(s >= -LP_TOL, s, q, np.array(omegas), active, duals, mu, conds)
    return res, status, new_cuts


# The pool file: the Y of every condition found by cutting planes (best_local is recomputed on
# load). They depend only on (in_A, out_A), not on the state or on Alice's measurements (Omega
# is recomputed in each check), so they are saved in data/pool_<in_A>_<out_A>.json and reused
# by later checks and runs.

def load_pool(in_A, out_A, data_dir):
    """The conditions saved in data_dir/pool_<in_A>_<out_A>.json (empty list if none)."""
    path = os.path.join(data_dir, f"pool_{in_A}_{out_A}.json")
    if not os.path.exists(path):
        return []
    Dm = Scenario(in_A, out_A, 2).Dm
    with open(path) as f:
        dirs = [np.array(Y) for Y in json.load(f)]
    return [Condition(Y, (Dm @ Y.T).max(axis=1)) for Y in dirs]


def save_to_pool(in_A, out_A, conditions, data_dir):
    """Add the Y of these conditions (integer, canonical) to the pool, each one once."""
    os.makedirs(data_dir, exist_ok=True)
    stored = {}
    for c in load_pool(in_A, out_A, data_dir) + list(conditions):
        stored[_canonical_key(c.dirs)] = c
    path = os.path.join(data_dir, f"pool_{in_A}_{out_A}.json")
    # write a temporary file, then rename it (atomic): checks running in parallel never read
    # a half-written pool. Two of them can still overwrite each other's new cuts (lost time only).
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump([c.dirs.tolist() for c in stored.values()], f)
    os.replace(tmp, path)


def known_conditions(in_A, out_A, out_B, data_dir):
    """Everything saved for (in_A, out_A) with at most out_B outcomes of Bob: the pool, plus the
    complete list with the most outcomes <= out_B (it contains the lists with fewer outcomes)."""
    out = [c for c in load_pool(in_A, out_A, data_dir) if len(c.dirs) <= out_B]
    saved = [n for n in range(2, out_B + 1) if os.path.exists(complete_path(in_A, out_A, n, data_dir))]
    if saved:
        out += Scenario.load(complete_path(in_A, out_A, max(saved), data_dir)).conditions
    return out
