"""
Enumeration of all conditions of a scenario (Appendix A of the paper): Alice with in_A
settings and out_A outcomes each, Bob with up to n outcomes.

The facet normals Y = (y_1, ..., y_n) of P(q), with y_n = 0, are the extreme rays of the cone
    C = {(y_1..y_{n-1}, t) : t_lambda >= 0 and t_lambda >= y_b . d_lambda for all b, lambda}
(Eq. (A2), with zeta = (y_1..y_{n-1}) and u = t), which Normaliz lists exactly (integers,
several threads). Each normal Y, with best_local(lambda) = max_b y_b . d_lambda, gives the
condition sum_lambda q_lambda best_local(lambda) >= Omega(Y); Omega is computed later, for
each state. Normals that give the same condition (relabelling or merging Bob's outcomes,
z and -z for two outcomes) are recognised with _canonical_key (scenario.py) and kept once;
the trivial conditions (positivity) are dropped.

Bob's outcomes 2, 3, ..., n are done in turn, each in a separate Python process (so that a
memory cap or a time limit stops only that computation). Each finished level is saved as
data/<in_A>_<out_A>_<n'>.json, with all conditions up to n' outcomes; a level already saved is
loaded, not recomputed, and stopping during a level loses only that level.
"""

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import PyNormaliz

from .scenario import Scenario, Condition, _canonical_key


def complete_path(in_A, out_A, n, data_dir):
    """Path of the saved list: data_dir/<in_A>_<out_A>_<n>.json."""
    return os.path.join(data_dir, f"{in_A}_{out_A}_{n}.json")


def cone_inequalities(sc, n):
    """The inequalities defining the cone C of Eq. (A2), one for each outcome b of Bob and
    strategy lambda:
        t_lambda - y_b . d_lambda >= 0
    (for b = n just t_lambda >= 0, since y_n = 0). Normaliz wants each one as a row r with
    r . (y_1, ..., y_{n-1}, t) >= 0: +1 at t_lambda and -d_lambda in the block of y_b."""
    L, D = sc.L, sc.D
    rows = []
    for b in range(n):
        for lam in range(L):
            r = [0] * ((n - 1) * D + L)
            r[(n - 1) * D + lam] = 1                              # + t_lambda
            if b < n - 1:
                r[b * D:(b + 1) * D] = (-sc.Dm[lam]).tolist()     # - y_b . d_lambda
            rows.append(r)
    return rows


def _do_level(in_A, out_A, n, prev_path, out_path, threads, max_memory_gb):
    """Compute the conditions with up to n outcomes of Bob and save them (run_enumeration runs
    this in a separate Python process)."""
    # stop with an error instead of crashing the computer
    if max_memory_gb is not None:
        limit = int(max_memory_gb * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    sc = Scenario(in_A, out_A, n)
    # start from the conditions with fewer outcomes, saved by the previous level
    found = {}
    if prev_path is not None:
        for c in Scenario.load(prev_path).conditions:
            found[_canonical_key(c.dirs)] = c
    PyNormaliz.NmzSetNumberOfNormalizThreads(threads)
    for ray in PyNormaliz.Cone(inequalities=cone_inequalities(sc, n)).ExtremeRays():
        # a ray is (y_1, ..., y_{n-1}, t): keep the directions Y. t = T for this Y, but T is
        # computed below for the canonical form of Y, which is a different (equivalent) Y
        y = ray[: (n - 1) * sc.D]
        # rays with all of y = 0 only say q_lambda >= 0: skip
        if not any(y):
            continue
        # the directions as the rows of Y, with y_n = 0 (Normaliz's convention); common factors
        # are removed by _canonical_key
        Y = np.zeros((n, sc.D), dtype=np.int64)
        Y[: n - 1] = np.reshape(y, (n - 1, sc.D))
        key = _canonical_key(Y)
        if key not in found:
            dirs = np.array(key)
            best_local = (sc.Dm @ dirs.T).max(axis=1)            # max_b y_b . d_lambda, for each lambda
            # trivial condition (best_local affine in lambda): never violated by quantum data, so
            # not stored, e.g. positivity
            if sc._is_affine(best_local):
                continue
            found[key] = Condition(dirs, best_local)
    sc.conditions = list(found.values())
    sc.save(out_path)


def run_enumeration(in_A, out_A, n, data_dir, threads=4, max_memory_gb=8, time_limit=None, verbose=True):
    """
    Enumerate (or load) all conditions for (in_A, out_A, n), saving each level in data_dir.
    threads       : cores used by Normaliz
    max_memory_gb : cap in GB for each level's process (default 8; None = no cap); Python and its
                    libraries alone take about 2 GB of it
    time_limit    : seconds per level (None = no limit)
    Returns the Scenario, or None if a level could not be finished.
    """
    os.makedirs(data_dir, exist_ok=True)
    final = complete_path(in_A, out_A, n, data_dir)
    if os.path.exists(final):
        return Scenario.load(final)

    prev = None
    for level in range(2, n + 1):
        path = complete_path(in_A, out_A, level, data_dir)
        if not os.path.exists(path):
            t0 = time.time()
            if verbose:
                print(f"  enumerating ({in_A},{out_A},{level}) ...", flush=True)
            # a new Python process, not a fork of this one: a fork can deadlock when this
            # process already runs threads (numpy, MOSEK, ...)
            args = json.dumps([in_A, out_A, level, prev, path, threads, max_memory_gb])
            code = f"import json; from onesided.enumeration import _do_level; _do_level(*json.loads({args!r}))"
            # OPENBLAS_NUM_THREADS=1: numpy's linear algebra needs no threads here, and otherwise it
            # reserves memory for all cores, which counts in max_memory_gb
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
                       OPENBLAS_NUM_THREADS="1")
            proc = subprocess.Popen([sys.executable, "-c", code], env=env)
            try:
                proc.wait(timeout=time_limit)
            except subprocess.TimeoutExpired:
                print(f"  stopped: time limit ({time_limit}s) reached at {level} outcomes")
                return None
            finally:
                if proc.poll() is None:          # still running (time limit, Ctrl-C, ...): stop it
                    proc.kill()
                    proc.wait()
            if proc.returncode != 0 or not os.path.exists(path):
                print(f"  could not finish {level} outcomes"
                      + (f" (memory cap {max_memory_gb} GB)" if max_memory_gb else "")
                      + "; levels with fewer outcomes are saved")
                return None
            if verbose:
                print(f"  done: {len(Scenario.load(path).conditions)} conditions, {time.time() - t0:.0f}s")
        prev = path
    return Scenario.load(final)
