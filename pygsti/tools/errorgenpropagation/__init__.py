"""
pyGSTi Error Generator Propagation Package

This package collects the tools used to propagate elementary error generators through
Clifford circuits and to convert the propagated error generators into probabilities and
Pauli expectation values. The public API is re-exported from the following submodules:

- `errgentypes`: shared type aliases and `TypeVar` definitions.
- `algebra`: closed-form commutator, composition, anticommutator and Pauli conjugation rules.
- `parallelutils`: parallelization configuration, thresholds, memory estimators and workers.
- `sensitivities`: stabilizer support/amplitude tableau math and `phi`/`alpha`/`alpha_pauli`.
- `expansions`: BCH, Magnus, Zassenhaus and Taylor expansions of error generator layers.
- `corrections`: ideal stabilizer baselines, tableau fidelities and probability/Pauli
  expectation corrections and approximations.
- `numerical`: dense-matrix numerical reference implementations used for validation.
- `polynomials`: symbolic polynomial error generator propagation routines.
- `fasterrgencalc`: optional Cython accelerations (`None` if the extension is unavailable).

Underscore-prefixed helpers and shared mutable dictionaries are also re-exported explicitly
so that internal callers and tests can reach them through this package.
"""
#***************************************************************************************************
# Copyright 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

from . import errgentypes
from . import algebra
from . import parallelutils
from . import sensitivities
from . import expansions
from . import corrections
from . import numerical
from . import polynomials

try:
    from . import fasterrgencalc
except ImportError:
    fasterrgencalc = None

# Public API.
from .errgentypes import *
from .algebra import *
from .parallelutils import *
from .sensitivities import *
from .expansions import *
from .corrections import *
from .numerical import *
from .polynomials import *

__all__ = [
    # Submodules
    'errgentypes', 'algebra', 'parallelutils', 'sensitivities', 'expansions', 'corrections',
    'numerical', 'polynomials', 'fasterrgencalc',
    # errgentypes
    'PauliPhaseUpdater', 'PauliPhaseZerosUpdater', 'AmplitudeOfStateType', 'BulkAmplitudeOfStateType',
    'BulkPhiType', 'BulkAlphaType', 'BulkAlphaPauliType',
    # algebra
    'errgen_coeff_label_to_stim_pauli_strs', 'error_generator_commutator', 'error_generator_composition',
    'error_generator_anticommutator', 'pauli_conjugation_composition', 'com', 'acom', 'pauli_product',
    'errorgen_pauli_action', 'iterative_error_generator_composition',
    # parallelutils
    'EGPROP_PREWARM_PACKAGES', 'DEFAULT_PARALLEL_THRESHOLDS', 'configure_errorgen_propagation_parallelization',
    'optimize_errorgen_propagation_parallelization', 'measure_lse_entry_size', 'estimate_magnus_peak_memory',
    'estimate_taylor_peak_memory', 'estimate_bulk_alpha_peak_memory',
    # sensitivities
    'random_support', 'in_stabilizer_support', 'compute_phase_reference', 'PAULI_PHASES_0', 'PAULI_PHASES_1',
    'PAULI_PHASES_0_DUAL', 'PAULI_PHASES_1_DUAL', 'PAULI_FLIPS', 'slow_pauli_phase_update',
    'slow_pauli_phase_update_all_zeros', 'pauli_phase_update', 'pauli_phase_update_all_zeros',
    'slow_amplitude_of_state', 'slow_bulk_amplitude_of_state', 'amplitude_of_state',
    'bulk_amplitude_of_state', 'phi', 'slow_bulk_phi', 'bulk_phi', 'alpha', 'slow_bulk_alpha', 'bulk_alpha',
    'alpha_pauli', 'slow_bulk_alpha_pauli', 'bulk_alpha_pauli',
    # expansions
    'bch_approximation', 'magnus_expansion', 'zassenhaus_formula', 'error_generator_taylor_expansion',
    # corrections
    'tableau_fidelities', 'tableau_fidelity', 'bitstring_to_tableau', 'stabilizer_probabilities',
    'stabilizer_probability', 'stabilizer_pauli_expectation', 'stabilizer_probability_correction',
    'stabilizer_pauli_expectation_correction', 'approximate_stabilizer_probability',
    'approximate_stabilizer_pauli_expectation', 'approximate_stabilizer_probabilities',
    'approximate_stabilizer_pauli_expectations',
    # numerical
    'errorgen_layer_to_matrix', 'error_generator_commutator_numerical', 'error_generator_composition_numerical',
    'error_generator_anticommutator_numerical', 'pauli_conjugation_composition_numerical', 'bch_numerical',
    'pairwise_bch_numerical', 'magnus_numerical', 'errorgen_pauli_action_numerical', 'zassenhaus_formula_numerical',
    'iterative_error_generator_composition_numerical', 'phi_numerical', 'alpha_numerical', 'alpha_pauli_numerical',
    'stabilizer_pauli_expectation_correction_numerical', 'approximate_stabilizer_pauli_expectation_numerical',
    'error_generator_taylor_expansion_numerical',
    # polynomials
    'error_generator_to_polynomial_variable_maps', 'error_generator_to_polynomial_variable_maps_by_gate',
    'errorgen_gate_contributors', 'construct_polynomial_parameter_vector_from_propagator',
    'magnus_symbolic_polynomial', 'error_generator_taylor_expansion_symbolic_polynomial',
    'stabilizer_probability_correction_symbolic_polynomial',
    'bulk_stabilizer_probability_correction_symbolic_polynomial',
    'stabilizer_pauli_expectation_correction_symbolic_polynomial',
    'bulk_stabilizer_pauli_expectation_correction_symbolic_polynomial',
]
