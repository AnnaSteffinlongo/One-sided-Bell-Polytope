# The one-sided Bell polytope

Code for the paper *An alternative approach to nonlocality: The one-sided Bell polytope*, [arXiv:2612.17107](https://arxiv.org/abs/2612.17107). It tests Bell locality with a linear program based on the one-sided Bell polytope defined in the paper.

## Requirements

Python 3.11 or later, with the packages listed in `requirements.txt`. Tested on Linux. Run the scripts from the top folder of the repository, which contains the package `onesided`.

* **PyNormaliz**, the Python interface of [Normaliz](https://github.com/Normaliz/Normaliz), enumerates the facet normals.
* **MOSEK** ([free academic licence](https://www.mosek.com/products/academic-licenses/)) solves the semidefinite program for Ω(ζ) when Bob has three or more outcomes. The solver can be changed with `Checker(..., sdp_solver=...)`.

## Usage

The code works in two steps:

1. `python prepare.py <in_A> <out_A> <out_B>` computes the conditions of a scenario and saves them in `data/`. Several scenarios are already there, including (3,2,4), used for the three Pauli measurements.
2. `Checker` loads the conditions and solves the linear program for a state and fixed measurements of Alice; `test_locality_given` does the same for given probabilities.

The examples and the tests:

```
python paper_example.py   # the two explicit examples of the paper (Tables II and IV)
python pauli_example.py   # example with three noisy Pauli measurements, as in Result 1
python tests.py           # quick checks of the code
```

`Checker` decides locality for all measurements of Bob with up to `out_B` outcomes. For example, for three noisy Pauli measurements on the maximally entangled state:

```python
import numpy as np
from onesided import Checker, qubit_povm

checker = Checker(in_A=3, out_A=2, out_B=4)               # loads data/3_2_4.json
povms = [qubit_povm(d, eta=0.72) for d in np.eye(3)]      # Eq. (30) with visibility 0.72
phi = np.array([1, 0, 0, 1]) / np.sqrt(2)                 # maximally entangled state
ans = checker.check(np.outer(phi, phi), povms)
print(ans)          # Answer(nonlocal, proof, method=exact, violation=4.56e-03)
terms, mu = ans.result.bell_inequality()                  # the violated Bell inequality
```

For a nonlocal result, `bell_inequality()` returns a Bell inequality from the dual linear program, and `ans.violation` is how much the correlations violate it.

For given probabilities, for example those of Table II:

```python
import numpy as np
from onesided import Scenario, test_locality_given

sc = Scenario.load("data/3_2_2.json")
pA = np.array([1, 0.5, 0.5, 0.6])                              # (1, p_A(1|x)), x = 1, 2, 3
v1 = np.array([[0.5, 0.5, 0.3, 0.4], [0.5, 0.2, 0.3, 0.3],
               [0.5, 0.1, 0.3, 0.1], [0.4, 0.3, 0.1, 0.4]])    # v_1^(y), y = 1, ..., 4 (Eq. (14))
V = [np.array([v, pA - v]) for v in v1]                        # rows v_1^(y), v_2^(y)
print(test_locality_given(sc, pA, V).local)                    # True
```

## Data

`data/<in_A>_<out_A>_<out_B>.json` holds the conditions for Alice with `in_A` settings of `out_A` outcomes each and Bob with up to `out_B` outcomes (`n` in the file). The files do not list all the facet normals, only those left after the reduction of Sec. V of the paper, without trivial conditions such as positivity. Each condition is a list of r rows, one for each of r outcomes of Bob: z_1, ..., z_{r−1}, followed by z_r = 0 for the last outcome.

`python prepare.py 3 2 4` generates `data/3_2_4.json` (delete the file first to regenerate it). The options `--threads` and `--max-memory-gb` set the cores and memory used by Normaliz (default 4 and 8 GB); `Checker(..., threads=..., max_memory_gb=...)` takes the same settings when it enumerates a missing file.

## Paper and code

Settings and outcomes are numbered from 1 in the paper and from 0 in the code; for example, the strategy λ = (1, 2, 1) of the paper is (0, 1, 0) in the code.

| Paper | Code |
|---|---|
| Facet normals (Appendix A) | `onesided/enumeration.py`, `prepare.py` |
| Linear program | `locality.solve_lp` |
| Eqs. (13) and (26), given probabilities | `locality.test_locality_given` |
| Eq. (29), all measurements of Bob | `Checker.check` |
| Bell inequality from the dual linear program | `LocalityResult.bell_inequality` |
| Examples of Sec. IV | `paper_example.py` |
| Three noisy Pauli measurements (Sec. VII) | `pauli_example.py` |

## Cutting planes

By default, `Checker` without a stored file enumerates the conditions. With `mode="cutting"`, or if the enumeration cannot finish, it uses cutting planes instead. The linear program is solved with only some of the facets, starting from those of the pair conditions, which gives a solution q. The code then looks for facets whose conditions are violated by this q, in the stored files with fewer outcomes of Bob, among those found in earlier runs, or with a seesaw over Bob's measurements, adds them, and solves the linear program again. Since every facet used gives a valid condition, if at some step no distribution q satisfies them, the correlations are nonlocal. If no further such facet is found, locality is not proven, because the search can miss facets. This method is not described in the paper. The facets found are saved in `data/pool_<in_A>_<out_A>.json`.

## Citation

If you use this code, please cite [arXiv:2612.17107](https://arxiv.org/abs/2612.17107).
