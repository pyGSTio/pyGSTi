"""Wildcard reference distances for subsystem-local gates in tensor-product models."""

import numpy as np
import pytest

from pygsti.baseobjs import Label, TensorProdBasis
from pygsti.models import create_crosstalk_free_model
from pygsti.processors import QubitProcessorSpec
from pygsti.protocols import gst


@pytest.mark.parametrize('depolarization', [0.0, 0.1])
def test_wildcard_reference_uses_component_basis_for_local_gate(depolarization):
    pytest.importorskip('cvxpy')
    processor = QubitProcessorSpec(2, ['Gxpi2'], geometry='line')
    target = create_crosstalk_free_model(processor)
    model = create_crosstalk_free_model(
        processor, depolarization_strengths={'Gxpi2': depolarization})
    gate_label = Label('Gxpi2')

    # A one-qubit gate has a 4x4 matrix, whereas the two-qubit model's basis
    # has dimension 16. This exercises the component-basis selection branch.
    assert isinstance(model.basis, TensorProdBasis)
    assert model.basis.dim == 16
    assert model.operation_blks['gates'][gate_label].to_dense().shape == (4, 4)

    references = gst._compute_1d_reference_values(
        target, {'local': model}, gst.GSTGaugeOptSuite(gaugeopt_argument_dicts={}))

    # The constructor's depolarization strength is the gate's half-diamond
    # distance from its ideal counterpart; preparation and measurement agree.
    np.testing.assert_allclose(references['local'][gate_label], depolarization, atol=1e-7)
    np.testing.assert_allclose(references['local']['SPAM'], 0.0, atol=1e-7)
