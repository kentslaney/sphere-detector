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
