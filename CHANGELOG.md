# Changelog

## 0.22.2

- Added `gemm_team_scratch_bound` and its per-dtype re-exports, an O(1)
  monotone upper bound for team workspaces (#46).
- Fixed `kernel_params` to keep the team LHS bound above the query when the
  RHS L2 way subtraction underflows (#48).
- Aligned all seven workspace crates and their internal dependency
  requirements at 0.22.2.

## 0.22.0

- Added `PackOperand<c64>` for `f64` and the `gemm_mixed_c64` driver for
  `c64 × f64 → c64`, with `gemm_mixed_c64_scratch` and
  `gemm_mixed_c64_with_stack`. The mixed driver does not take a runtime
  conjugation flag. (#39)
