"""
Checks that the enumeration, the locality tests for given correlations and for quantum
states and the cutting planes run and give the expected results. Run:  python tests.py

The checks work in temporary folders and do not use the stored files in data/.
"""
import shutil
import tempfile
import numpy as np
import qutip as qtp
from onesided import Checker, qubit_povm, test_locality_given
from onesided.enumeration import run_enumeration
from onesided.locality import LP_TOL

tmp = tempfile.mkdtemp()

# --- enumeration from scratch (Appendix A) ----------------------------------------
assert len(run_enumeration(3, 2, 4, tmp, threads=1, verbose=False).conditions) == 22
assert len(run_enumeration(2, 3, 3, tmp, threads=1, verbose=False).conditions) == 30
print("enumeration: OK (22 and 30 conditions)")

# --- given correlations: Tables II and IV of the paper, with the (3,2,2) list --------
sc = run_enumeration(3, 2, 2, tmp, threads=1, verbose=False)
pA = np.array([1, 0.5, 0.5, 0.6])
v1 = np.array([[0.5, 0.5, 0.3, 0.4], [0.5, 0.2, 0.3, 0.3],
               [0.5, 0.1, 0.3, 0.1], [0.4, 0.3, 0.1, 0.4]])         # Table II, Eq. (14)
assert test_locality_given(sc, pA, [np.array([v, pA - v]) for v in v1]).local
v1[2] = [0.5, 0, 0.3, 0.1]                                          # Table IV, Eq. (16)
assert not test_locality_given(sc, pA, [np.array([v, pA - v]) for v in v1]).local
print("given correlations: OK (Table II local, Table IV nonlocal)")

# --- three noisy Pauli measurements, exact ----------------------------------------
checker = Checker(3, 2, 4, data_dir=tmp, verbose=False)    # the list just enumerated
paulis = np.eye(3)
phi = qtp.ket2dm(qtp.bell_state("00")).full()

# white noise on the maximally entangled state: local at 1/sqrt(2), nonlocal at 0.72
assert checker.check(phi, [qubit_povm(d, 1 / np.sqrt(2)) for d in paulis]).margin > -LP_TOL
assert not checker.check(phi, [qubit_povm(d, 0.72) for d in paulis]).local
print("noisy Pauli measurements, exact: OK (local at 1/sqrt2, nonlocal at 0.72)")

# --- the same with cutting planes, from an empty folder -----------------------------
empty = tempfile.mkdtemp()
cutting = Checker(3, 2, 3, mode="cutting", data_dir=empty, verbose=False)
assert cutting.check(phi, [qubit_povm(d, 0.72) for d in paulis]).certified
assert not cutting.check(phi, [qubit_povm(d, 0.70) for d in paulis]).certified
print("noisy Pauli measurements, cutting planes: OK (0.72 certified nonlocal, 0.70 not)")

shutil.rmtree(tmp)
shutil.rmtree(empty)
print("all tests passed")
