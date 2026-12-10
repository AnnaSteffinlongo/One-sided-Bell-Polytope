"""
onesided: Bell locality when Alice's measurements are fixed and Bob's are arbitrary,
following "An alternative approach to nonlocality: The one-sided Bell polytope".

Main entry point:
    from onesided import Checker
    checker = Checker(in_A=2, out_A=4, out_B=4)
    ans = checker.check(rho, alice_povms)
"""

from .scenario import Scenario, Condition
from .quantum import QuantumSetup, qubit_povm, werner, pure_state_with_bloch, random_pure_state
from .locality import test_locality, test_locality_given, LocalityResult
from .cutting_planes import test_locality_cutting_planes
from .check import Checker, Answer
from .enumeration import run_enumeration
