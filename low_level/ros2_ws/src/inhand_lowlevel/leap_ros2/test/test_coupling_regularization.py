"""Checks for absolute and relative degeneracy of the coupling solve."""
import unittest
from types import SimpleNamespace

import numpy as np

from leap_ros2.contact_model_grampc import SoftContactV3


class CouplingRegularizationTest(unittest.TestCase):
    def coupled(self, G, K):
        problem = SimpleNamespace(
            Gmat=G, object_unconstrained_dims=np.arange(len(G)),
            enable_coupling=True, K_coup_stored={})
        return SoftContactV3.get_K_coup(problem, 0., K)

    def test_near_zero_matrix_with_condition_number_one(self):
        # Previously, cond(GKGT)=1 bypassed regularization and removed all K.
        K = np.eye(3)
        G = 1e-8 * np.eye(3)
        np.testing.assert_allclose(self.coupled(G, K), K, rtol=0., atol=2e-10)

    def test_exactly_zero_matrix(self):
        K = np.eye(3)
        np.testing.assert_array_equal(self.coupled(np.zeros((3, 3)), K), K)

    def test_rank_deficiency_preserves_unaffected_stiffness(self):
        Kc = self.coupled(np.diag([1., 1., 0.]), np.eye(3))
        residual = 1e-6 / (1. + 1e-6)
        np.testing.assert_allclose(Kc, np.diag([residual, residual, 1.]),
                                   rtol=0., atol=1e-15)

    def test_relative_ill_conditioning_still_regularizes(self):
        Kc = self.coupled(np.diag([1., 1., 1e-5]), np.eye(3))
        self.assertGreater(Kc[2, 2], .99)
        self.assertLess(Kc[0, 0], 1e-6)

    def test_resolved_full_rank_matrix_keeps_exact_coupling(self):
        # Cover both ordinary and small matrices above the absolute threshold.
        I = np.eye(3)
        G = np.hstack([I, I])
        expected = .5 * np.block([[I, -I], [-I, I]])
        for scale in [1., 1e-5]:
            with self.subTest(scale=scale):
                np.testing.assert_allclose(self.coupled(scale*G, np.eye(6)),
                                           expected, rtol=0., atol=1e-14)


if __name__ == '__main__':
    unittest.main()
