# Core ML CPU batched matmul after transpose

This is a standalone issue reproduction using only NumPy and coremltools. It
creates a float32 MIL program that transposes a `(3, 8, length)` input to
`(8, 3, length)` and multiplies each matrix by its transpose. It compares the
Core ML CPU prediction with NumPy for a control length and the failing length.
No detector code, model weights, JAX, or stablehlo-coreml are needed.

On macOS with the dependencies installed, run:

```sh
python repro/coreml_batched_matmul.py
```

Expected: both cases pass. On the machine tested, the process exits with status
1 and prints approximately:

```text
length=1024: Core ML[0,0,0]=969.666443, NumPy=969.666504, max error=0.000183, PASS
length=38016: Core ML[0,0,0]=0.000000, NumPy=38025.148438, max error=38485.074219, FAIL
```

Observed with coremltools 9.1.dev1, NumPy 2.5.5, Python 3.12.11, macOS
27.2.1 (build 26B131), arm64, and `CPU_ONLY`. The model uses the iOS 18
minimum deployment target and float32 compute. The difference occurs after
conversion and prediction; this reproduction does not establish whether the
cause lies in conversion, optimization, or the Core ML runtime.
