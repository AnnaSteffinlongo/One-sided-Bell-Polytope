"""
The Checker: create it once at the top of your script, then ask it, for a state and
measurements of Alice, "local for all measurements of Bob?"

    checker = Checker(in_A=2, out_A=4, out_B=4)
    ans = checker.check(rho, alice_povms)

If the complete list of conditions for (in_A, out_A, out_B) is saved, it is loaded and every
check is the exact LP of Eq. (29): a proof either way, whatever the mode. The mode only says what to do
when the list is not saved:
  "enumerate" (default) : enumerate it now. Each finished level (2, 3, ... outcomes of Bob) is
                saved; if you stop the run, the level in progress is lost, the others are kept.
  "cutting"   : do not enumerate; the checks use cutting planes (not in the paper; see
                cutting_planes.py), starting from everything
                known for (in_A, out_A): saved lists with fewer outcomes of Bob, conditions
                found in earlier checks (the pool).
                "nonlocal" is a proof, "no violation found" is not.
If the enumeration cannot finish (memory cap, time limit), the checks use cutting planes.
"""

import os
import time

import numpy as np

from .scenario import Scenario
from . import quantum
from .quantum import QuantumSetup
from .locality import test_locality, LP_TOL
from .cutting_planes import test_locality_cutting_planes, known_conditions
from .enumeration import run_enumeration, complete_path


class Answer:
    """The answer of Checker.check: local or not, whether it is a proof, and the LP result."""

    def __init__(self, local, certified, method, margin, result, info=""):
        self.local = local          # True / False
        self.certified = certified  # True if the answer is a proof
        self.method = method        # "exact" or "cutting"
        self.margin = margin        # LP margin s: local iff s >= -LP_TOL
        self.borderline = abs(margin) < 10 * LP_TOL   # s close to 0: judge the decision yourself
        self.result = result        # the underlying LocalityResult (q, duals, ...)
        self.info = info            # cutting planes: why they stopped

    @property
    def violation(self):
        """How much the correlations violate the Bell inequality of the dual: max(0, -margin)."""
        return max(0.0, -self.margin)

    def __repr__(self):
        if self.certified:
            word = ("local" if self.local else "nonlocal") + ", proof"
        else:
            word = f"local for the conditions checked, not a proof ({self.info})"
        value = "" if self.local else f", violation={self.violation:.2e}"
        flag = ", borderline" if self.borderline else ""
        return f"Answer({word}, method={self.method}{value}{flag})"


class Checker:
    """
    Decides, for a state and fixed measurements of Alice, whether the correlations are local
    for all measurements of Bob (Eq. (29)), with the facet normals of (in_A, out_A, out_B).

    in_A, out_A : Alice's number of settings and of outcomes per setting
    out_B       : max number of outcomes of Bob (out_B = d_B^2 covers ALL of Bob's
                  measurements; Bob's qubit -> 4)
    mode        : "enumerate" | "cutting"  (see top of this file)
    threads     : cores used by the enumeration
    max_memory_gb : optional memory cap in GB for the enumeration (None = no cap; about 2 GB
                  of it go to Python and its libraries)
    enumeration_time_limit : optional seconds per level of the enumeration (None = until done)
    omega_bound : True = use the cheap upper bound on Bob's worst case and do the SDP only
                  for conditions that might matter (same answer, faster). False = all SDPs.
    sdp_solver  : cvxpy solver for Omega with 3+ outcomes (default "MOSEK")
    data_dir    : folder of the saved lists (default: data/ next to the package folder)
    verbose     : print what is loaded, enumerated or searched
    """

    def __init__(self, in_A, out_A, out_B=4, mode="enumerate", threads=4, max_memory_gb=8,
                 enumeration_time_limit=None, omega_bound=True, sdp_solver="MOSEK",
                 data_dir=None, verbose=False):
        if mode not in ("enumerate", "cutting"):
            raise ValueError(f"unknown mode {mode}")
        self.in_A, self.out_A, self.out_B = in_A, out_A, out_B
        self.omega_bound = omega_bound
        quantum.SDP_SOLVER = sdp_solver
        self.data_dir = data_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        self.verbose = verbose
        self.full = None                  # Scenario with the complete list, if available
        if os.path.exists(complete_path(in_A, out_A, out_B, self.data_dir)) or mode == "enumerate":
            # loads the list if it is saved, otherwise enumerates it
            self.full = run_enumeration(in_A, out_A, out_B, self.data_dir, threads,
                                        max_memory_gb, enumeration_time_limit, verbose)
        if self.full is None:             # mode "cutting", or the enumeration could not finish
            # everything known that is valid here (all of it state independent)
            self.known = known_conditions(in_A, out_A, out_B, self.data_dir)
            if verbose:
                print(f"no complete list: checks use cutting planes, starting from "
                      f"{len(self.known)} known conditions")
        elif verbose:
            print(f"complete list: {len(self.full.conditions)} conditions -> exact checks")

    def check(self, rho, povms, search=True, **cutting_kw):
        """
        rho    : state on A (x) B
        povms  : list (one per setting) of lists of POVM elements. POVMs with fewer
                 than out_A elements are completed with zero elements (e.g. a
                 projective measurement in a scenario with out_A = 4).
        search : (only without complete list) False = use only the known conditions,
                 no search for new ones: fast and deterministic, "nonlocal" still a proof.
        cutting_kw : passed to the cutting planes (max_iter, time_limit, max_memory_gb, restarts,
                 iters, seed, verbose); ignored for exact checks.
        Returns an Answer.
        """
        if len(povms) != self.in_A:
            raise ValueError(f"{len(povms)} settings given, the Checker has in_A = {self.in_A}")
        dA = np.asarray(povms[0][0]).shape[0]
        padded = [list(P) + [np.zeros((dA, dA))] * (self.out_A - len(P)) for P in povms]
        qs = QuantumSetup(rho, padded)
        if self.full is not None:
            res = test_locality(self.full, qs, omega_bound=self.omega_bound)
            return Answer(res.local, True, "exact", res.margin, res)

        t0 = time.time()
        res, status, new_cuts = test_locality_cutting_planes(
            Scenario(self.in_A, self.out_A, self.out_B), qs, pool=self.known, search=search,
            data_dir=self.data_dir, **cutting_kw)
        self.known += new_cuts             # for the next checks (the pool file is already updated)
        if self.verbose:
            print(f"cutting planes: {status}, {time.time() - t0:.1f}s")
        proof = status == "nonlocal (certified)"
        return Answer(not proof, proof, "cutting", res.margin, res, status)
