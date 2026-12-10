"""
Quantum side: shared state rho_AB, Alice's POVMs M_{a|x}, and Bob's best score Omega(zeta).

    Alice's operators O = [1, M_{a|x} for a < k_x - 1] (D of them; the last outcome of each
    setting is fixed by the others) give D operators on Bob's side
        X_j = tr_A[(O_j otimes 1) rho],
    i.e. rho_B and the conditional states rho_{a|x}: the vector S of Eq. (27).

    A condition is given by r vectors y_1..y_r in R^D, the facet normal zeta (see scenario.py).
    For each of them X_y = sum_j y[j] X_j  [X_b = z_b . S], and
        Omega(y_1..y_r) = max over Bob's POVMs {B_b} of sum_b tr[B_b X_{y_b}]     [Eq. (28)].

    r = 2 has a closed form (sum of positive eigenvalues); r >= 3 is a small SDP.
"""


import warnings
import numpy as np
import qutip as qtp
import cvxpy as cp

# ----------------------------------------------------------------------------
# Constructors (built with qutip, returned as numpy arrays)
# ----------------------------------------------------------------------------

def qubit_povm(direction, eta=1.0, kind="white"):
    """
    Binary qubit POVM [M_0, M_1] along `direction` (a 3-vector, normalised inside).
    kind="white"    : M_{0/1} = (Id +- eta n.sigma)/2, the noisy Pauli measurements of Eq. (30)
                      for n along the axes
    kind="onesided" : M_0 = eta |+n><+n|, M_1 = 1 - M_0
    Returns a list of two 2x2 numpy arrays.
    """
    n = np.asarray(direction)
    n = n / np.linalg.norm(n)
    n_sigma = n[0] * qtp.sigmax() + n[1] * qtp.sigmay() + n[2] * qtp.sigmaz()
    if kind == "white":
        M0 = 0.5 * (qtp.qeye(2) + eta * n_sigma)
    elif kind == "onesided":
        M0 = eta * 0.5 * (qtp.qeye(2) + n_sigma)
    else:
        raise ValueError(kind)
    return [M0.full(), (qtp.qeye(2) - M0).full()]


def pure_state_with_bloch(r):
    """
    A two-qubit pure state whose reduced state on Alice has Bloch vector r
    (|r| <= 1). Bob's side is the Schmidt partner. Returns the 4x4 density matrix.
    """
    rhoA = 0.5 * (qtp.qeye(2) + r[0] * qtp.sigmax() + r[1] * qtp.sigmay() + r[2] * qtp.sigmaz())
    w, V = rhoA.eigenstates()
    w = np.clip(w, 0, None)          # |r| = 1 can give tiny negative eigenvalues
    psi = np.sqrt(w[0]) * qtp.tensor(V[0], qtp.basis(2, 0)) + np.sqrt(w[1]) * qtp.tensor(V[1], qtp.basis(2, 1))
    return qtp.ket2dm(psi).full()


def random_pure_state(dA=2, dB=2, rng=None):
    """Random pure state on C^dA (x) C^dB (qutip's rand_ket), as a density matrix."""
    return qtp.ket2dm(qtp.rand_ket([dA, dB], seed=rng)).full()


def werner(p):
    """Two-qubit Werner state p |phi+><phi+| + (1-p) Id/4, with |phi+> = (|00> + |11>)/sqrt2."""
    phi_plus = qtp.tensor(qtp.basis(2, 0), qtp.basis(2, 0)) + qtp.tensor(qtp.basis(2, 1), qtp.basis(2, 1))
    phi_plus = phi_plus.unit()
    return (p * qtp.ket2dm(phi_plus) + (1 - p) * qtp.qeye([2, 2]) / 4).full()



# ----------------------------------------------------------------------------
# Bob's best score Omega (max over POVMs)
# ----------------------------------------------------------------------------

class _SDPCache:
    """
    Precompiled cvxpy problems  min tr K  s.t.  K >= X_b  (K Hermitian), one per (r, d),
    so that the problem is built once and only the matrices X_b change.
    """

    def __init__(self):
        self.problems = {}

    def get(self, r, d):
        if (r, d) not in self.problems:
            K = cp.Variable((d, d), hermitian=True)
            Xs = [cp.Parameter((d, d), hermitian=True) for _ in range(r)]
            cons = [K - X >> 0 for X in Xs]
            prob = cp.Problem(cp.Minimize(cp.real(cp.trace(K))), cons)
            self.problems[(r, d)] = (prob, K, Xs, cons)
        return self.problems[(r, d)]


_SDP = _SDPCache()

SDP_SOLVER = "MOSEK"      # set with Checker(..., sdp_solver=...)

def _sdp_solver():
    """The SDP solver chosen in SDP_SOLVER, after checking that cvxpy has it."""
    if SDP_SOLVER not in cp.installed_solvers():
        raise RuntimeError(f"SDP solver {SDP_SOLVER} is not available to cvxpy "
                           f"(installed: {cp.installed_solvers()}).")
    return SDP_SOLVER


def bob_worst_case(Xs, want_povm=False):
    """
    Bob's best score Omega(zeta) = max_{B_b} sum_b tr[B_b X_b] of Eq. (28), for the operators
    Xs = [X_1, ..., X_r]. Returns Omega, and also the optimal POVM [B_1, ..., B_r] if
    want_povm = True.

    1 outcome  : tr X_1
    2 outcomes : tr X_2 + (sum of positive eigenvalues of X_1 - X_2)     (exact)
    3+ outcomes: SDP, solved in its dual form  min tr K  s.t.  K >= X_b for every b
    """

    r = len(Xs)
    if r == 1:
        val = np.trace(Xs[0]).real
        return (val, [np.eye(len(Xs[0]))]) if want_povm else val
    if r == 2:
        w, V = np.linalg.eigh(Xs[0] - Xs[1])
        val = np.trace(Xs[1]).real + w[w > 0].sum()
        if want_povm:
            P = V[:, w > 0] @ V[:, w > 0].conj().T
            return val, [P, np.eye(len(P)) - P]
        return val

    d = Xs[0].shape[0]
    prob, K, Xpar, cons = _SDP.get(r, d)
    for x_param, X in zip(Xpar, Xs):
        x_param.value = X
    solver = _sdp_solver()
    # MOSEK on one thread: these SDPs are tiny, and more threads only overload the machine
    # when many checks run in parallel (same time and results, a quarter of the CPU).
    options = {"mosek_params": {"MSK_IPAR_NUM_THREADS": 1}} if solver == "MOSEK" else {}
    prob.solve(solver=solver, **options)
    if prob.status != "optimal":
        warnings.warn(
            f"\n\n*** WARNING: Bob's worst-case SDP was not solved to optimality ***\n"
            f"  solver: {SDP_SOLVER}, status: '{prob.status}', value: {prob.value}\n")
    val = prob.value
    if want_povm:
        # the optimal POVM: the dual variables of the constraints K >= X_b
        povm = [c.dual_value for c in cons]
        return val, povm
    return val


# ----------------------------------------------------------------------------
# Quantum data for one state + one set of Alice measurements
# ----------------------------------------------------------------------------

class QuantumSetup:
    """
    The data of Sec. VI of the paper for a state rho and fixed POVMs of Alice.

    rho         : density matrix on A (x) B
    alice_povms : list over settings x of lists [M_{0|x}, ..., M_{k_x-1|x}]; every setting must
                  have the same number of outcomes (the Checker pads with zero elements)
    check       : verify that rho is a state and the POVMs are POVMs (tolerance 1e-9)
    The local dimensions dA, dB are read from Alice's POVM elements and the size of rho.

    Attributes:
      Xops : the D operators X_j = tr_A[(O_j otimes 1) rho] on Bob's side, for
             O = [1, M_{a|x} for each x and a < k_x - 1], i.e. rho_B and the conditional
             states rho_{a|x} (the vector S of Eq. (27))
      pA   : their traces, Alice's marginals in Collins-Gisin form (1, p_A(a|x), ...), Eq. (5)
    Methods: X(y) = y . S, omega(dirs) = Omega(zeta), bob_data(povm_B) = Bob's vectors v_b.
    """

    def __init__(self, rho, alice_povms, check=True):
        self.rho = np.asarray(rho, dtype=complex)
        self.povms = [[np.asarray(M, dtype=complex) for M in povm] for povm in alice_povms]
        dA = self.povms[0][0].shape[0]
        dB = self.rho.shape[0] // dA
        self.dA, self.dB = dA, dB
        if check:
            self._check()
        ops = [np.eye(dA)]
        for povm in self.povms:
            ops += povm[:-1]
        rho = qtp.Qobj(self.rho, dims=[[dA, dB], [dA, dB]])
        # ptrace(1) keeps subsystem 1 (Bob), i.e. traces out Alice
        self.Xops = np.array([(qtp.tensor(qtp.Qobj(O), qtp.qeye(dB)) * rho).ptrace(1).full() for O in ops])
        self.pA = np.array([np.trace(X).real for X in self.Xops])   # Alice's marginals

    def _check(self):
        tol = 1e-9          # only to catch mistakes in the input
        assert np.isclose(np.trace(self.rho), 1, rtol=0, atol=tol), "tr rho != 1"
        assert np.linalg.eigvalsh(self.rho).min() > -tol, "rho not PSD"
        for povm in self.povms:
            assert np.allclose(sum(povm), np.eye(self.dA), rtol=0, atol=tol), "POVM does not sum to 1"
            for M in povm:
                assert np.linalg.eigvalsh(M).min() > -tol, "POVM element not PSD"

    def X(self, y):
        """The operator X = y . S = sum_j y[j] X_j on Bob's side (Eq. (27))."""
        return sum(v * X for v, X in zip(y, self.Xops))

    def omega(self, dirs, want_povm=False):
        """Omega(zeta) of Eq. (28) for the condition with rows dirs (see bob_worst_case)."""
        return bob_worst_case([self.X(y) for y in dirs], want_povm=want_povm)

    def bob_data(self, povm_B):
        """Bob's vectors v_b = tr[B_b S] of Eq. (5) for the POVM povm_B = [B_1, ..., B_r]: row b is
        (p_B(b), p(a, b|x) for each x and a < k_x - 1), the joint probabilities in
        Collins-Gisin form. Returns an r x D array."""
        return np.array([[np.trace(X @ B).real for X in self.Xops] for B in povm_B])

