## 🐞Describing the bug

A float32 MIL program that transposes an input and performs a batched matrix multiplication converts successfully but returns incorrect results with `CPU_ONLY` for a long inner dimension. On the tested machine, an inner dimension of 16,383 agrees with NumPy, while 16,384 produces incorrect entries. At 38,016, an entry that should be approximately 38,025 is zero.

The reproduction uses only coremltools and NumPy. It does not establish whether the fault is in coremltools conversion or the Core ML framework; guidance on the appropriate place to report it would be appreciated.

## Stack Trace

None. Conversion and prediction both complete without an exception.

## To Reproduce

Run this script on macOS with coremltools and NumPy installed. It creates a MIL `transpose` followed by `matmul` and compares both cases against NumPy. It exits with status 1 if either comparison fails.

```python
"""Reproduce incorrect batched matmul results on Core ML CPU (macOS only)."""
import platform
import sys

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def main():
    print(f"Python: {platform.python_version()}, platform: {platform.platform()}")
    print(f"coremltools: {ct.__version__}, numpy: {np.__version__}")
    failed = False
    for length in (1024, 38016):
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(3, 8, length), dtype=types.fp32)],
            opset_version=ct.target.iOS18,
        )
        def program(x):
            data = mb.transpose(x=x, perm=[1, 0, 2])
            return mb.matmul(x=data, y=data, transpose_y=True)

        x = np.random.default_rng(0).normal(size=(3, 8, length)).astype(np.float32)
        model = ct.convert(
            program, source="milinternal", minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY, compute_precision=ct.precision.FLOAT32,
        )
        actual = next(iter(model.predict({"x": x}).values()))
        data = x.transpose(1, 0, 2)
        expected = data @ data.transpose(0, 2, 1)
        ok = np.allclose(actual, expected, rtol=1e-4, atol=1e-3)
        print(f"length={length}: Core ML[0,0,0]={actual[0,0,0]:.6f}, "
              f"NumPy={expected[0,0,0]:.6f}, max error={np.max(np.abs(actual-expected)):.6f}, "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
```

Expected: both comparisons pass. Observed:

```text
length=1024: Core ML[0,0,0]=969.666443, NumPy=969.666504, max error=0.000183, PASS
length=38016: Core ML[0,0,0]=0.000000, NumPy=38025.148438, max error=38485.074219, FAIL
```

Replacing the script's lengths with `16383` and `16384` gives:

```text
length=16383: Core ML[0,0,0]=16255.124023, NumPy=16255.125977, max error=0.005859, PASS
length=16384: Core ML[0,0,0]=16257.703125, NumPy=16257.704102, max error=16787.433594, FAIL
```

The first displayed entry still agrees at 16,384; the large error is in other entries. With float32 values, these lengths correspond to 65,532 and 65,536 bytes per row. The full input at length 16,384 has 393,216 elements. This boundary has only been checked for this shape and environment.

## System environment

- coremltools: 9.1.dev1
- OS: macOS 27.2.1 (build 26B131), arm64
- Python: 3.12.11
- NumPy: 2.5.5
- Compute units: `CPU_ONLY`
- Minimum deployment target: iOS 18
- Compute precision: float32

## Additional context

The long case also failed with `pass_pipeline=ct.PassPipeline.EMPTY` added to `ct.convert`, with the same result. Direct batched multiplication of an already transposed input produced the expected result in a separate test; the failure reproduced with the transpose inside the MIL program. Only the environment above was tested.

[Issue #2906](https://github.com/apple/coremltools/issues/2906) also describes size-dependent incorrect CPU results, but its reproduction uses elementwise multiplication followed by a short-axis reduction (as opposed to a batched matmul) and reports a boundary around 65,536 total elements, rather than bytes per row. Its two reported shapes matched NumPy on this machine. The issues may still share an underlying cause.
