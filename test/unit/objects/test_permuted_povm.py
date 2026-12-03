"""Unit tests for Phase 2 Stage 1: relabel-only permuted POVM across ExplicitOpModel,
LocalNoiseModel, and CloudNoiseModel (probabilities, parameter updates, and derivatives).
"""
import itertools
import numpy as np

from pygsti.circuits import Circuit
from pygsti.models import (
    create_crosstalk_free_model,
    create_cloud_crosstalk_model,
    create_explicit_model,
)
from pygsti.processors import QubitProcessorSpec

from ..util import BaseCase


class RelabelOnlyPermutedPOVMTester(BaseCase):

    def test_explicit_and_implicit_agree_on_all_3q_permutations(self):
        pspec = QubitProcessorSpec(3, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(pspec)
        exp = create_explicit_model(pspec)

        layers = [('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 2)]
        for perm in itertools.permutations((0, 1, 2)):
            c = Circuit(layers, line_labels=perm)
            p_lnm = lnm.probabilities(c)
            p_exp = exp.probabilities(c)
            self.assertEqual(set(p_lnm.keys()), set(p_exp.keys()))
            for k in p_lnm:
                self.assertAlmostEqual(p_lnm[k], p_exp[k], places=12)

    def test_string_qubit_labels_Qd_Qa_agree_across_families(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=('Qd', 'Qa'))
        lnm = create_crosstalk_free_model(pspec)
        exp = create_explicit_model(pspec)

        c_auto = Circuit([('Gxpi2', 'Qd'), ('Gxpi2', 'Qd'), ('Gypi2', 'Qa')])
        self.assertEqual(c_auto.line_labels, ('Qa', 'Qd'))
        p_lnm = lnm.probabilities(c_auto)
        p_exp = exp.probabilities(c_auto)
        self.assertEqual(set(p_lnm.keys()), set(p_exp.keys()))
        for k in p_lnm:
            self.assertAlmostEqual(p_lnm[k], p_exp[k], places=12)
        # Qa is 50/50 (0 or 1), Qd is 1 -> outcomes '01' and '11'
        self.assertAlmostEqual(p_exp[('01',)], 0.5, places=12)
        self.assertAlmostEqual(p_exp[('11',)], 0.5, places=12)

    def test_permuted_povm_preserves_parameters_and_dprobs_local_noise(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        lnm = create_crosstalk_free_model(
            pspec, ideal_spam_type='computational',
            depolarization_strengths={'Gxpi2': 0.01, 'povm': 0.02},
            depolarization_parameterization='depolarize',
        )
        self._assert_permuted_grads_match_bitswap(lnm, lnm.povm_blks['layers']['Mdefault'])

    def test_permuted_povm_preserves_parameters_and_dprobs_cloud_noise(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        cnm = create_cloud_crosstalk_model(
            pspec, depolarization_strengths={'povm': 0.02},
            depolarization_parameterization='depolarize',
        )
        self._assert_permuted_grads_match_bitswap(cnm, cnm.povm_blks['layers']['Mdefault'])

    def test_permuted_povm_preserves_parameters_and_dprobs_explicit_full_tp(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        for sim in ('matrix', 'map'):
            with self.subTest(sim=sim):
                exp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
                exp.sim = sim
                self._assert_permuted_grads_match_bitswap(exp, exp.povms['Mdefault'])

    def _assert_permuted_grads_match_bitswap(self, mdl, povm):
        # Two Gxpi2 pulses on qubit 0 put qubit 0 in |1> (nonzero Z polarization, so depolarizing POVM has nonzero gradient)
        c01 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1)], line_labels=(0, 1))
        c10 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1)], line_labels=(1, 0))
        swap = lambda d: {(k[0][::-1],): v for k, v in d.items()}

        idx = povm.gpindices_as_array()
        self.assertGreater(len(idx), 0)

        # Perturb POVM parameters and confirm both (0, 1) and (1, 0) move identically
        v = mdl.to_vector().copy()
        v[idx] += 0.03 * np.random.default_rng(42).standard_normal(len(idx))
        mdl.from_vector(v)

        p01 = mdl.probabilities(c01)
        p10 = swap(mdl.probabilities(c10))
        for k in p01:
            self.assertAlmostEqual(p01[k], p10[k], places=12)

        d01 = mdl.sim.dprobs(c01)
        d10 = swap(mdl.sim.dprobs(c10))
        grad_norm_01 = np.linalg.norm([d01[k][idx] for k in d01])
        grad_norm_10 = np.linalg.norm([d10[k][idx] for k in d10])
        self.assertGreater(grad_norm_01, 1e-4)
        self.assertAlmostEqual(grad_norm_01, grad_norm_10, places=6)
        for k in d01:
            np.testing.assert_allclose(d01[k], d10[k], atol=1e-6, rtol=1e-5)

    def test_explicit_and_implicit_agree_on_subsets_and_written_povms(self):
        from pygsti.circuits import POVM_TARGET_DEFER
        pspec = QubitProcessorSpec(3, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(pspec)
        cnm = create_cloud_crosstalk_model(pspec)
        exp = create_explicit_model(pspec)

        # Flip qubit 0 to |1>, leave 1 and 2 in |0>
        base_layers = [('Gxpi2', 0), ('Gxpi2', 0)]
        cases = [
            (Circuit(base_layers, line_labels=(0,)), ('1',)),
            (Circuit(base_layers, line_labels=(0, 2)), ('10',)),
            (Circuit(base_layers, line_labels=(2, 0)), ('01',)),
            (Circuit(base_layers + ['Mdefault'], line_labels=(0,)), ('1',)),
            (Circuit(base_layers + ['Mdefault'], line_labels=(2, 0)), ('01',)),
            (Circuit(base_layers + [('Mdefault', 2, 0)]), ('01',)),
            (Circuit(base_layers, line_labels=(POVM_TARGET_DEFER,)), ('100',)),
            (Circuit(base_layers + [('Mdefault', POVM_TARGET_DEFER)]), ('100',)),
        ]
        for c, expected_outcome in cases:
            with self.subTest(circuit=c.str):
                p_lnm = lnm.probabilities(c)
                p_cnm = cnm.probabilities(c)
                p_exp = exp.probabilities(c)
                self.assertEqual(set(p_lnm.keys()), set(p_exp.keys()))
                self.assertEqual(set(p_cnm.keys()), set(p_exp.keys()))
                self.assertAlmostEqual(p_exp[expected_outcome], 1.0, places=12)
                for k in p_lnm:
                    self.assertAlmostEqual(p_lnm[k], p_exp[k], places=12)
                    self.assertAlmostEqual(p_cnm[k], p_exp[k], places=12)
