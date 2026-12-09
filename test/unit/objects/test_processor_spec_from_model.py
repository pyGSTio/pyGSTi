"""
`ExplicitOpModel.create_processor_spec` carries the model's state preparations and POVMs into
the processor specification, as ideal (pure / projective) specifiers.
"""
import numpy as np

from pygsti.baseobjs import Label
from pygsti.circuits import Circuit
from pygsti.io import write_empty_protocol_data
from pygsti.modelmembers.instruments import Instrument
from pygsti.modelmembers.povms import create_from_pure_vectors
from pygsti.modelpacks import smq1Q_XY, smq2Q_XYICNOT
from pygsti.models import modelconstruction as mc
from pygsti.processors import QubitProcessorSpec
from pygsti.protocols import GateSetTomographyDesign
from pygsti.tools import change_basis, vec_to_stdmx

from ..util import BaseCase, with_temp_path


def _round_trip(pspec):
    return QubitProcessorSpec.from_nice_serialization(pspec.to_nice_serialization())


class SpamInProcessorSpecTester(BaseCase):

    def test_modelpack_specs_are_unchanged(self):
        # Default names already specify the ideal SPAM, so no non-standard specifiers appear.
        for mp in (smq1Q_XY, smq2Q_XYICNOT):
            pspec = mp.processor_spec()
            self.assertEqual(tuple(pspec.prep_names), ('rho0',))
            self.assertEqual(tuple(pspec.povm_names), ('Mdefault',))
            self.assertEqual(pspec.nonstd_preps, {})
            self.assertEqual(pspec.nonstd_povms, {})

    def test_names_and_specifiers_are_carried(self):
        tm = smq1Q_XY.target_model('static')
        tm.povms['Mfoo'] = tm.povms.pop('Mdefault')
        tm.preps['rho1'] = tm.preps['rho0'].copy()  # |0>, under a name that would otherwise mean |1>
        plus, minus = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
        tm.povms['Mx'] = create_from_pure_vectors([('p', plus), ('m', minus)], 'static', tm.basis,
                                                  'default', tm.state_space)
        pspec = tm.create_processor_spec()

        self.assertEqual(tuple(pspec.prep_names), ('rho0', 'rho1'))
        self.assertEqual(tuple(pspec.povm_names), ('Mfoo', 'Mx'))
        self.assertEqual(pspec.nonstd_preps, {'rho1': 'rho_0'})
        self.assertEqual(pspec.nonstd_povms['Mfoo'], 'Mz')
        mx = pspec.nonstd_povms['Mx']
        self.assertEqual(set(mx.keys()), {'p', 'm'})
        self.assertArraysAlmostEqual(np.outer(mx['p'][0], mx['p'][0].conj()), np.outer(plus, plus))
        self.assertArraysAlmostEqual(np.outer(mx['m'][0], mx['m'][0].conj()), np.outer(minus, minus))

        # The spec rebuilds a model with the same probabilities, through serialization too.
        rebuilt = mc.create_explicit_model(_round_trip(pspec), ideal_spam_type='full')
        for rho in ('rho0', 'rho1'):
            for layers in ([('Gxpi2', 0), ('Mfoo',)], [('Gypi2', 0), ('Mx',)]):
                c = Circuit([(rho,)] + layers, line_labels=(0,))
                expected, actual = tm.probabilities(c), rebuilt.probabilities(c)
                self.assertEqual(set(expected.keys()), set(actual.keys()))
                for k in expected:
                    self.assertAlmostEqual(expected[k], actual[k])

    def test_non_ideal_spam_raises(self):
        # Mirrors the error for a gate that isn't unitary.
        tm = smq1Q_XY.target_model('full')
        tm.povms['Mdefault'].depolarize(0.1)
        with self.assertRaisesRegex(ValueError, "not projective"):
            tm.create_processor_spec()

        tm = smq1Q_XY.target_model('full')
        tm.preps['rho0'].depolarize(0.1)
        with self.assertRaisesRegex(ValueError, "not a pure state"):
            tm.create_processor_spec()

    def test_model_without_spam_gives_spec_without_spam(self):
        tm = smq1Q_XY.target_model('static')
        tm.preps.clear()
        tm.povms.clear()
        pspec = tm.create_processor_spec()
        self.assertEqual(tuple(pspec.prep_names), ())
        self.assertEqual(tuple(pspec.povm_names), ())

    @with_temp_path
    def test_empty_protocol_data_header_with_string_povm_specifier(self, pth):
        tm = smq1Q_XY.target_model('static')
        tm.povms['Mfoo'] = tm.povms.pop('Mdefault')
        pspec = tm.create_processor_spec()
        self.assertEqual(pspec.nonstd_povms, {'Mfoo': 'Mz'})
        edesign = GateSetTomographyDesign(pspec, [[Circuit([('Gxpi2', 0)], line_labels=(0,))]])
        write_empty_protocol_data(pth, edesign, sparse=False)
        with open(pth + '/data/dataset.txt') as f:
            header = [line for line in f if line.startswith('## Columns')][0]
        self.assertEqual(header.strip(), '## Columns = 0 count, 1 count')


class DictPovmSpecifierTester(BaseCase):

    def test_multi_component_effects(self):
        e = np.identity(4)
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', povm_names=['Mpar'],
                                   nonstd_povms={'Mpar': {'even': [e[0], e[3]], 'odd': [e[1], e[2]]}})
        mdl = mc.create_explicit_model(pspec, ideal_spam_type='full')
        povm = mdl.povms['Mpar']
        self.assertEqual(list(povm.keys()), ['even', 'odd'])
        self.assertArraysAlmostEqual(vec_to_stdmx(povm['even'].to_dense(), mdl.basis), np.diag([1, 0, 0, 1]))
        self.assertArraysAlmostEqual(vec_to_stdmx(povm['odd'].to_dense(), mdl.basis), np.diag([0, 1, 1, 0]))


class InstrumentsInProcessorSpecTester(BaseCase):

    @staticmethod
    def _round_trip_model(pspec):
        mdl = mc.create_explicit_model(pspec)
        rebuilt = mc.create_explicit_model(_round_trip(mdl.create_processor_spec()))
        return mdl, rebuilt

    def assertSameInstruments(self, mdl, rebuilt):
        self.assertEqual(list(mdl.instruments.keys()), list(rebuilt.instruments.keys()))
        for name, inst in mdl.instruments.items():
            self.assertEqual(list(inst.keys()), list(rebuilt.instruments[name].keys()))
            for k, member in inst.items():
                self.assertArraysAlmostEqual(member.to_dense(), rebuilt.instruments[name][k].to_dense())

    def test_computational_instrument(self):
        mdl, rebuilt = self._round_trip_model(QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Iz']))
        self.assertEqual(mdl.create_processor_spec().nonstd_instruments, {})
        self.assertSameInstruments(mdl, rebuilt)

        mdl.instruments['Imeas'] = mdl.instruments.pop('Iz')
        self.assertEqual(mdl.create_processor_spec().nonstd_instruments, {Label('Imeas'): 'Iz'})

    def test_measure_and_prepare_instruments(self):
        p, m = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
        pp, mm, pm, mp = np.kron(p, p), np.kron(m, m), np.kron(p, m), np.kron(m, p)
        cases = [
            # measure, then reset to |0> (one term per member)
            (1, 'Ireset', {'p0': [('0', '0')], 'p1': [('0', '1')]}),
            # Z-parity: two terms per member
            (2, 'Iparity', {'even': [('00', '00'), ('11', '11')], 'odd': [('01', '01'), ('10', '10')]}),
            # X-parity: as above in a rotated basis, where the terms' weights are degenerate
            (2, 'Ixparity', {'even': [(pp, pp), (mm, mm)], 'odd': [(pm, pm), (mp, mp)]}),
            # Z-parity, then reset: a member's terms share an output, so their input states are only
            # determined up to a change of basis within their span
            (2, 'Iparityreset', {'even': [('00', '00'), ('00', '11')], 'odd': [('01', '01'), ('01', '10')]}),
        ]
        for nq, name, spec in cases:
            pspec = QubitProcessorSpec(nq, ['Gxpi2'], geometry='line', instrument_names=[name],
                                       nonstd_instruments={name: spec})
            self.assertSameInstruments(*self._round_trip_model(pspec))

    def test_non_ideal_instruments_raise(self):
        mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Iz']))
        lossy = Instrument({k: 0.9 * v.to_dense() for k, v in mdl.instruments['Iz'].items()})
        mdl.instruments['Iz'] = lossy
        with self.assertRaisesRegex(ValueError, "not trace preserving"):
            mdl.create_processor_spec()

        # A coherent (Lueders) measurement of a rank-2 projector isn't measure-and-prepare.
        P = np.diag([1, 0, 0, 1.]); Q = np.identity(4) - P
        mdl = mc.create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'))
        mdl.instruments['Icoh'] = Instrument({
            'even': change_basis(np.kron(P, P), 'std', mdl.basis),
            'odd': change_basis(np.kron(Q, Q), 'std', mdl.basis)})
        with self.assertRaisesRegex(ValueError, "not a sum of measure-and-prepare terms"):
            mdl.create_processor_spec()


class InstrumentSpecSerializationTester(BaseCase):

    def test_single_term_members(self):
        # A member given by one (effect, prep) pair used to come back as a dense operator.
        spec = {'p0': [('0', '0')], 'p1': [('0', '1')]}
        pspec = QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Ireset'], nonstd_instruments={'Ireset': spec})
        loaded = _round_trip(pspec)
        self.assertEqual(loaded.instrument_specifier('Ireset'), spec)
