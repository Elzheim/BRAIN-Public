# Third-party notices / 제3자 권리 고지

Scope: forward TLR CPU research edition 0.1.0. Third-party material retains its own terms. Original BRAIN material follows the license scope in NOTICE.

| Component | License | Use |
|---|---|---|
| NumPy 2.3.5 | BSD-3-Clause (core) | External pip dependency; also the reduction schedule adapted in brain_grid/kernels.cpp |
| actions/checkout v4 | MIT | External CI action |
| actions/setup-python v5 | MIT | External CI action |
| Python 3.12 | PSF and applicable bundled terms | External interpreter |
| C++ compiler and runtime | Applicable compiler/runtime licenses | External build tool |

## NumPy-derived reduction schedule

`brain_grid/kernels.cpp` (function `residual_sum`) follows NumPy's pairwise summation implementation. To preserve attribution conservatively, this portion is treated as an adaptation of NumPy and is covered by the upstream BSD-3-Clause notice in [LICENSES/NumPy-BSD-3-Clause.txt](LICENSES/NumPy-BSD-3-Clause.txt). The BRAIN implementation integrates squared residual calculation and contiguous arrays in C++. Do not replace the upstream notice with BRAIN's own copyright statement.

Reference: [NumPy v2.3.5 loops_utils.h.src](https://github.com/numpy/numpy/blob/v2.3.5/numpy/_core/src/umath/loops_utils.h.src); [upstream LICENSE.txt](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt). The original imported code identifies NumPy as the source of the schedule; the exact historical upstream revision used during design was not recorded.

CI action licenses: [checkout](https://github.com/actions/checkout/blob/v4/LICENSE), [setup-python](https://github.com/actions/setup-python/blob/v5/LICENSE). No external dataset, third-party illustration, wheel, native binary or dependency source tree is intentionally distributed here. Audit actual transitive/bundled notices before distributing binaries or containers. Dependencies are installed separately.

