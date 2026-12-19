# Changelog

## 0.22.0

- Added `PackOperand<c64>` for `f64` and the `gemm_mixed_c64` driver for
  `c64 × f64 → c64`, with `gemm_mixed_c64_scratch` and
  `gemm_mixed_c64_with_stack`. The mixed driver does not take a runtime
  conjugation flag. (#39)
