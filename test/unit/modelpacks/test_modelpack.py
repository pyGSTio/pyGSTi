import numpy as np

from pygsti.circuits import Circuit
from pygsti.circuits.circuitconstruction import to_circuits
from pygsti.modelpacks import smq1Q_XYZI, smq2Q_XYI, smq2Q_XYI1, smq2Q_XYI2, smq2Q_XYICPHASE
from pygsti.tools import vec_to_stdmx
from ..util import BaseCase


class SingleActiveQubitModelpackTester(BaseCase):
    def test_joint_readout(self):
        outcomes = ('00', '01', '10', '11')
        for pack in (smq2Q_XYI1, smq2Q_XYI2):
            with self.subTest(pack=type(pack).__module__):
                model = pack.target_model('static')
                povm = model.povms['Mdefault']
                self.assertEqual(tuple(povm), outcomes)
                for i, outcome in enumerate(outcomes):
                    effect = vec_to_stdmx(povm[outcome].to_dense(), model.basis)
                    np.testing.assert_allclose(effect, np.diag(np.eye(4)[i]), atol=1e-12)

    def test_rotations_on_declared_qubit(self):
        for labels in ((0, 1), ('Qleft', 'Qright')):
            reference = smq2Q_XYI.target_model('static', qubit_labels=labels)
            for pack, active, flipped in ((smq2Q_XYI1, 0, '10'), (smq2Q_XYI2, 1, '01')):
                model = pack.target_model('static', qubit_labels=labels)
                for name in ('Gxpi2', 'Gypi2'):
                    gate = (name, labels[active])
                    with self.subTest(labels=labels, gate=gate):
                        np.testing.assert_allclose(model.operations[gate].to_dense(),
                                                   reference.operations[gate].to_dense(), atol=1e-12)
                        circuit = Circuit([gate, gate], line_labels=labels)
                        probs = model.probabilities(circuit)
                        self.assertAlmostEqual(sum(probs.values()), 1.0)
                        self.assertAlmostEqual(probs[flipped], 1.0)


class ModelpackBase:
    def test_indexed_circuits(self):
        fiducials_default = self.modelpack.fiducials()
        self.assertEqual(fiducials_default, self.expected_fiducials_default)

        fiducials_new_idx = self.modelpack.fiducials([n + 10 for n in self.modelpack._sslbls])
        self.assertEqual(fiducials_new_idx, self.expected_fiducials_new_idx)


class Modelpack1QTester(ModelpackBase, BaseCase):
    modelpack = smq1Q_XYZI
    expected_fiducials_default = to_circuits(
        [(), (('Gxpi2', 0), ), (('Gypi2', 0), ), (('Gxpi2', 0), ('Gxpi2', 0)), (('Gxpi2', 0), ('Gxpi2', 0), ('Gxpi2', 0)),
         (('Gypi2', 0), ('Gypi2', 0), ('Gypi2', 0))], line_labels=[0]
    )
    expected_fiducials_new_idx = to_circuits(
        [(), (('Gxpi2', 10), ), (('Gypi2', 10), ), (('Gxpi2', 10), ('Gxpi2', 10)), (('Gxpi2', 10), ('Gxpi2', 10), ('Gxpi2', 10)),
         (('Gypi2', 10), ('Gypi2', 10), ('Gypi2', 10))], line_labels=[10]
    )


class Modelpack2QTester(ModelpackBase, BaseCase):
    modelpack = smq2Q_XYICPHASE
    expected_fiducials_default = to_circuits(
        [(), (('Gxpi2', 1), ), (('Gypi2', 1), ), (('Gxpi2', 1), ('Gxpi2', 1)), (('Gxpi2', 0), ), (('Gxpi2', 0), ('Gxpi2', 1)),
         (('Gxpi2', 0), ('Gypi2', 1)), (('Gxpi2', 0), ('Gxpi2', 1), ('Gxpi2', 1)), (('Gypi2', 0), ), (('Gypi2', 0), ('Gxpi2', 1)),
         (('Gypi2', 0), ('Gypi2', 1)), (('Gypi2', 0), ('Gxpi2', 1), ('Gxpi2', 1)), (('Gxpi2', 0), ('Gxpi2', 0)),
         (('Gxpi2', 0), ('Gxpi2', 0), ('Gxpi2', 1)), (('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1)),
         (('Gxpi2', 0), ('Gxpi2', 0), ('Gxpi2', 1), ('Gxpi2', 1))], line_labels=[0, 1]
    )
    expected_fiducials_new_idx = to_circuits(
        [(), (('Gxpi2', 11), ), (('Gypi2', 11), ), (('Gxpi2', 11), ('Gxpi2', 11)), (('Gxpi2', 10), ), (('Gxpi2', 10), ('Gxpi2', 11)),
         (('Gxpi2', 10), ('Gypi2', 11)), (('Gxpi2', 10), ('Gxpi2', 11), ('Gxpi2', 11)), (('Gypi2', 10), ), (('Gypi2', 10), ('Gxpi2', 11)),
         (('Gypi2', 10), ('Gypi2', 11)), (('Gypi2', 10), ('Gxpi2', 11), ('Gxpi2', 11)), (('Gxpi2', 10), ('Gxpi2', 10)),
         (('Gxpi2', 10), ('Gxpi2', 10), ('Gxpi2', 11)), (('Gxpi2', 10), ('Gxpi2', 10), ('Gypi2', 11)),
         (('Gxpi2', 10), ('Gxpi2', 10), ('Gxpi2', 11), ('Gxpi2', 11))], line_labels=[10, 11]
    )
