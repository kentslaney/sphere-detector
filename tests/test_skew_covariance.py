import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.export import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir

from sphere_detector.detect import _skew_covariance


@unittest.skipUnless(sys.platform == "darwin", "Core ML prediction requires macOS")
class SkewCovarianceTest(unittest.TestCase):
    def test_coreml_matches_jax_at_detector_ray_length(self):
        import coremltools as ct
        from sphere_detector.cml import convert

        centered = np.random.default_rng(0).normal(size=(3, 8, 128, 297)).astype(np.float32)
        counts = np.full((8,), 128 * 297, dtype=np.int32)
        fn = jax.jit(_skew_covariance)
        exported = export(fn)(jnp.asarray(centered), jnp.asarray(counts))
        module = ir.Module.parse(exported.mlir_module(), context=jax_mlir.make_ir_context())
        model = ct.convert(
            convert(module), source="milinternal", minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY, compute_precision=ct.precision.FLOAT32,
        )
        actual = next(iter(model.predict({"centered": centered, "counts": counts}).values()))
        np.testing.assert_allclose(actual, np.asarray(fn(centered, counts)), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
