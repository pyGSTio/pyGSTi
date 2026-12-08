"""
Magnus collision-multiplicity calibration: why the pair cutoff is scaled by 1 / sqrt(K_emp * M).

This is a self-contained profiling and calibration script for the pyGSTi error generator
propagation Magnus expansion. It depends only on `pygsti`, `numpy`, and the Python standard
library.

    python magnus_collision_multiplicity_calibration.py                 # standard (minutes; see below)
    python magnus_collision_multiplicity_calibration.py --mode quick    # smoke check, a few seconds
    python magnus_collision_multiplicity_calibration.py --mode full --workers 8 --json out.json
    python magnus_collision_multiplicity_calibration.py --verify-accuracy

Contents
--------
1. Why this calibration exists (the pair pre-filter and the collision problem)
2. Noise model and rate scaling (why H, S/C/A scale differently)
3. Support-aware multiplicity proxies M_p1 and M_p2
4. Why an empirical K_emp instead of the abstract K_max(n)
5. Random-walk (sqrt(M)) versus coherent (M) accumulation, plus --verify-accuracy
6. CLI modes and the reproduced headline number

--------------------------------------------------------------------------------------------------
1. Why this calibration exists
--------------------------------------------------------------------------------------------------
The Magnus expansion sums commutators of error generator layers. The second-order term is

    Omega_2 = (1/2) * sum_{i > j} [A_i, A_j],

where A_i is the error generator of layer i. Each pair of terms (e1 in layer i, e2 in layer j) contributes
`0.5 * v1 * v2 * [e1, e2]`, where `v` denotes the rate of that elementary error generator
and that contribution lands on one or more output labels.

Pair pre-filtering: before calling `error_generator_commutator`, the expansion code can skip any
pair whose weight `|0.5 * v1 * v2|` is below a `pair_truncation_threshold`. This is the expensive
part of the calculation, so skipping tiny pairs is the speed win. Similar pre-filtering is applied
to higher-order magnus terms (with a different order-related prefactor) as well.

The collision problem: a single output label `lbl` can receive contributions from up to `M`
overlapping layer pairs (the "collision multiplicity"). If every one of those skipped pairs is
just below the threshold `T`, the accumulated error on `lbl` can be as large as `M * T`.

The fix is to scale the pair cutoff with the multiplicity:

    pair_cutoff = T / (kappa * sqrt(K_emp * M_proxy))

with `kappa = 4.0` (the largest single-commutator output magnitude, see section 4) and
`K_emp = 2.472` (the empirical collision ratio, see section 4). The square root is justified in
section 5. This script measures K_emp directly so the constant can be re-checked at any time.

--------------------------------------------------------------------------------------------------
2. Noise model and rate scaling
--------------------------------------------------------------------------------------------------
The test model includes (`Gcphase`, `Gxpi2`, `Gypi2`) and every gate and the SPAM operations
carry a local Lindblad error generator spanning all four elementary sectors H (Hamiltonian), S (stochastic),
C (correlation), and A (active). The model is seeded (`model_seed=42`) and the circuit is seeded
(`circuit_seed=123`) so every number in this file is reproducible.

Rate scaling differs by sector because of how pyGSTi parameterizes the rates:

* `H_params` scales the Hamiltonian rates linearly: a Hamiltonian rate of size `h` gives an
  error rate of size `h`. With `h_scale = 0.00125`, the Hamiltonian rates are about `1e-3`.
* `SCA_params` parameterizes the Cholesky factor `L` of the Kossakowski matrix
  `K = L @ L.conj().T`. The S, C, and A rates are entries of `K`, which are quadratic in `L`.
  A factor `sca_scale` on `L` therefore scales the S, C, and A rates by `sca_scale**2`. With
  `sca_scale = 0.075`, that is `0.075**2 ~ 5.6e-3`.

So the same nominal scale value does not give the same rate size in every sector. Measured on the depth-2
propagated layers, the mean absolute rate is about `9.5e-4` (4q and 16q alike):
H averages about `9e-4`, S about `3e-3`, and C and A about `6e-4`. A `spam_scale = 0.00125`
is used for the SPAM generators.

--------------------------------------------------------------------------------------------------
3. Support-aware multiplicity proxies (M_p1 and M_p2)
--------------------------------------------------------------------------------------------------
Each error generator label acts on a support (a set of qubits). Two terms can only produce a
nonzero commutator if their supports overlap, so the number of candidate collisions depends on
how many terms of each layer touch each qubit. Let `c_i[q]` be the number of terms of layer `i`
that act non-trivially on qubit `q`. `_layer_support_statistics` returns this table (`counts`).

Order 2 and Order 3 Phase 1 (pairs of layers):

    M_p1 = max_q  sum_{j < i} min(c_i[q], c_j[q])

Vectorized, this is the sum over the strict lower triangle of the `(i, j)` axes `(0, 1)`:
`np.minimum(counts[:, None, :], counts[None, :, :])` masked by `np.tril(..., k=-1)`, summed over
axes `(0, 1)`, then maximized over qubits.

Order 3 Phase 2 (outer commutators with the accumulated rows and columns):
Phase 2 performs `2 * (L - 1)` outer commutators, each pairing one layer with an accumulated
operator built from the other layers. The proxy is

    M_p2 = max_q  ( sum_{i=1}^{L-1} c_i[q]  +  sum_{k=0}^{L-2} c_k[q] )

vectorized as `counts[1:].sum(axis=0) + counts[:-1].sum(axis=0)`, maximized over qubits.

Both proxies are floors of 1.0 so that single-layer circuits do not divide by zero.

--------------------------------------------------------------------------------------------------
4. Why an empirical K_emp instead of the abstract K_max(n)
--------------------------------------------------------------------------------------------------
Two different quantities are measured, and they are easy to confuse:

(a) The single-commutator output magnitude `kappa`. Exhaustive enumeration of
    `error_generator_commutator` over all ordered pairs of canonical 1q, 2q, and 3q labels gives
    `max_lbl |[e1, e2]_lbl| = 4.0` for every qubit count. The maximum is attained in the
    H/C, C/C, C/A, and A/A sector pairs. The H/H, H/S, H/A, S/C, and S/A pairs have a maximum of
    2.0, and S/S vanishes identically. So `kappa = 4.0` is independent of qubit counts.

(b) The partner multiplicity `K`: how many partner terms can share an output label. For
    self-contracting two-index C and A generators, the abstract worst case grows as

        K_max(n) = 2 * 4**(n - 1) - 1,      which gives 1, 7, 31 on 1q, 2q, 3q.

    This worst case is never reached in practice. More than 90% of pairs lie in the
    cross-multiplication channel (K <= 2), and physical propagated circuits populate sparse
    local supports. So instead of the abstract K_max(n), this script measures the empirical ratio

        k_ratio = max_collisions / M_proxy.

    Across every regime that was measured (propagated circuits up to 100 qubits, and dense random
    layers on 2q and 3q), the largest observed ratio is `k_ratio_max = 2.472`. It is attained at
    `16q, depth = 2`, where the maximum collision count is `712` and `M_p1 = 288`, giving
    `712 / 288 = 2.4722...`. The 100q, depth = 2 case gives `712 / 328 = 2.1707`.

Using the empirical value (rather than K_max(n)) keeps the cutoff from being needlessly tight on
large systems, and it is checked by the calibration in this file.

--------------------------------------------------------------------------------------------------
5. Random-walk (sqrt(M)) versus coherent (M) accumulation
--------------------------------------------------------------------------------------------------
If the skipped contributions landing on one label all added up coherently, the accumulated error
would be `M * (pair cutoff)`, and the cutoff would have to scale as `1 / M`. That is far too
tight. The data and the algebra both point to an uncorrelated random walk instead:

* Pauli commutators carry alternating signs. `[P, Q] = +/- 2i R` depends on whether `P` and `Q`
  commute, and the sign flips between pairs; Clifford propagation also flips `H`/`C`/`A` signs
  (`P -> +/- P'`) across layers.
* For `H`, `C`, and `A` inputs, the rates are signed and close to zero-mean (Hamiltonian rates and
  off-diagonal Kossakowski entries).
* Stochastic (`S`) terms behave differently as inputs—for CPTP models every input `S` rate is
  non-negative (`s_P >= 0`)—yet still obey random-walk cancellation in the commutator sums:
  - Two `S` inputs never interact (`[S_P, S_Q] = 0`), and `[H, S]`, `[S, C]`, `[S, A]` always
    multiply `s_P` by a signed `H`/`C`/`A` rate and alternating Pauli/Clifford signs, and never
    emit an output `S` label.
  - Output `S` labels in `Omega_2` and `Omega_3` arise exclusively from `[H, C]`/`[C, H]`,
    `[C, A]`/`[A, C]`, and `[A, A]` via `C_{R,R} = 2 S_R`. Because `H`, `C`, and `A` are traceless
    superoperators while every `S_P` has the same nonzero trace, `Tr([L1, L2]) = 0` forces
    `sum_P Omega_k[S_P] = 0` for all `k >= 2`: commutator contributions onto the `S` sector are
    strictly zero-sum and sign-balanced (redistribution that can even yield negative multi-qubit
    final `S` rates when `Omega_1[S_P] = 0`, consistent with a CPTP composed channel whose
    single-step logarithm lies slightly outside the Markovian cone).

So sub-threshold contributions landing on any label (`H`, `S`, `C`, or `A`) behave like an
uncorrelated random walk whose standard deviation grows as `O(sqrt(M))`, not `O(M)` (assuming
typical Clifford-frame and Pauli-commutator sign decorrelation across layers; highly structured,
non-randomized coherent blocks can align more coherently). Using the square root gives the cutoff

    pair_cutoff = T / (4 * sqrt(K_emp * M))        (kappa = 4, K_emp = 2.472)

A coherent `1 / M` cutoff would shrink the cutoff by an extra factor of `sqrt(K_emp * M)` (`~27x`
at `M = 288` to `~123x` at `M = 6088`), whereas random-walk scaling is what the calibration data
supports.

`--verify-accuracy` checks the choice directly. It computes the Order 2 Magnus sum twice on the
same propagated layers: once with no pair pre-filter (`pair_truncation_threshold = 0.0`, the
exact reference), and once with the scaled cutoff `T / (4 * sqrt(K_emp * M_p1))`. It prints
`max(|diff|) / T` for each label. A value at or below 1 means the scaled cutoff stays within the
target accuracy `T`.

--------------------------------------------------------------------------------------------------
6. CLI modes and the reproduced headline number
--------------------------------------------------------------------------------------------------
* `--mode quick` (a few seconds, M2 only): propagated `4q` at `d = 1, 2`, `16q` at `d = 2`, and
  dense `2q` at `L = 2, 4`. It still reproduces `K_emp = 2.472` from the `16q, d = 2` case.
* `--mode standard` (default): Suite A propagated circuits at `4q, 8q, 16q` for `d = 1, 2, 4`
  (M2 and M3 Phase 2), plus `100q` at `d = 2` (M2). Suite B dense random layers at `2q` for
  `L in {2, 4, 6}` and `k_terms in {12, 40, 120}` (M2 and M3 Phase 2), plus `3q` at `L = 2`,
  `k_terms = 40` (M2). The `100q, d = 2` case includes the global maximum of the 16q case as well
  as the `712 / 328` ratio.
  Runtime: the M3 Phase 2 cases dominate. Expect minutes on a single core, not seconds. Use
  `--workers` to parallelize the 100q case.
* `--mode full`: adds `d = 8` on `4q, 8q, 16q`, adds `3q` at `L = 4, k_terms = 150`, and runs the
  100q cases at `d = 2, 4, 8` with a `SharedWorkerPool` (`--workers`, default 4).

Other options:
* `--workers N`: number of worker processes for the 100q M2 counting (default 1 in quick and
  standard modes, 4 in full mode).
* `--max-pair-work W`: skip any case whose exact pair-work estimate exceeds `W` (recorded as
  `skipped_budget`). The default `1e8` covers all `--mode full` cases, including `100q, d = 8`
  (`~6.38e7`).
* `--json OUT.json`: write every record plus the summary to a JSON file.
* `--verify-accuracy`: run the section 5 accuracy check on the `16q, d = 2` layers.

The output is a Markdown table per suite and a summary line that states the reproduced K_emp.
"""

# ***************************************************************************************************
# Copyright 2015, 2019, 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
# ***************************************************************************************************

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import warnings

import numpy as np

from pygsti.baseobjs import Label, QubitSpace
from pygsti.baseobjs.errorgenbasis import CompleteElementaryErrorgenBasis
from pygsti.algorithms.randomcircuit import create_random_circuit
from pygsti.errorgenpropagation.errorpropagator import ErrorGeneratorPropagator
from pygsti.errorgenpropagation.localstimerrorgen import LocalStimErrorgenLabel as _LSE
from pygsti.modelmembers.operations import (
    ComposedOp,
    LindbladErrorgen,
    ExpErrorgenOp,
    StaticCliffordOp,
    EmbeddedErrorgen,
    ComposedErrorgen,
)
from pygsti.modelmembers.povms import ComposedPOVM, ComputationalBasisPOVM
from pygsti.modelmembers.states import ComposedState, ComputationalBasisState
from pygsti.models import LocalNoiseModel
from pygsti.processors import QubitProcessorSpec
from pygsti.tools import errorgenpropagation as eprop
from pygsti.tools import mptools as mpt
from pygsti.tools.errorgenpropagation.algebra import error_generator_commutator
from pygsti.tools.errorgenpropagation.parallelutils import _layer_support_statistics
from pygsti.tools.lindbladtools import random_CPTP_error_generator_rates


# ***************************************************************************************************
# Constants (doc sections 2, 4, 6)
# ***************************************************************************************************

# Model and circuit seeds and rate scales (section 2). These match the staged calibration exactly.
MODEL_SEED = 42
CIRCUIT_SEED = 123
H_SCALE = 0.00125
SCA_SCALE = 0.075
SPAM_SCALE = 0.00125

# The commutator output bound kappa and the empirical collision ratio K_emp (section 4).
KAPPA_MAX = 4.0
K_EMP = 2.472
# Target accuracy used by the optional --verify-accuracy check (section 5).
VERIFY_T_VALUES = (1e-8, 1e-10)

# Case lists (section 6).
QUICK_PROPAGATED = ((4, 1), (4, 2), (16, 2))  # (num_qubits, depth), M2 only
QUICK_DENSE_2Q_LAYERS = (2, 4)
STANDARD_PROPAGATED_QUBITS = (4, 8, 16)
STANDARD_PROPAGATED_DEPTHS = (1, 2, 4)
FULL_PROPAGATED_DEPTHS = (1, 2, 4, 8)
PROPAGATED_100Q_DEPTHS_STANDARD = (2,)
PROPAGATED_100Q_DEPTHS_FULL = (2, 4, 8)
DENSE_2Q_LAYERS = (2, 4, 6)
DENSE_2Q_KTERMS = (12, 40, 120)
DENSE_3Q_LAYERS_STANDARD = (2,)
DENSE_3Q_LAYERS_FULL = (2, 4)
DENSE_3Q_KTERMS_STANDARD = (40,)
DENSE_3Q_KTERMS_FULL = (40, 150)

DEFAULT_MAX_PAIR_WORK = 1e8
DEFAULT_FULL_WORKERS = 4


# ***************************************************************************************************
# Noise model and random circuits (doc section 2; mirrors model_builder.py)
# ***************************************************************************************************

def build_four_sector_clifford_model(num_qubits, seed=42, h_scale=0.0025, sca_scale=0.0025,
                                     spam_scale=0.001):
    """
    Build a stabilizer-evotype LocalNoiseModel whose gates and SPAM carry all four sectors.

    Every gate ('Gcphase', 'Gxpi2', 'Gypi2') is a Clifford unitary followed by an exponentiated
    Lindblad error generator with H, S, C, and A components. Single-qubit gates use a 1-qubit
    generator; the two-qubit 'Gcphase' uses a 2-qubit generator. The SPAM operations use a
    1-qubit generator embedded on every qubit.

    Returns (model, pspec).
    """
    gate_names = ["Gcphase", "Gxpi2", "Gypi2"]
    pspec = QubitProcessorSpec(
        num_qubits,
        gate_names,
        geometry="line",
        availability={"Gcphase": "all-edges"},
    )

    gate_dictionary = {}
    for i, gate_name in enumerate(gate_names):
        if gate_name in ("Gxpi2", "Gypi2"):
            # Single-qubit gate: one generator on one qubit.
            rates = random_CPTP_error_generator_rates(
                num_qubits=1,
                errorgen_types=("H", "S", "C", "A"),
                H_params=(0.0, h_scale),
                SCA_params=(0.0, sca_scale),
                seed=seed + i,
            )
            state_space = QubitSpace(1)
        else:
            # Two-qubit gate: one generator on two qubits.
            rates = random_CPTP_error_generator_rates(
                num_qubits=2,
                errorgen_types=("H", "S", "C", "A"),
                H_params=(0.0, h_scale),
                SCA_params=(0.0, sca_scale),
                seed=seed + 10 + i,
            )
            state_space = QubitSpace(2)

        lindblad_err = LindbladErrorgen.from_elementary_errorgens(
            rates,
            parameterization="CPTPLND",
            state_space=state_space,
            evotype="stabilizer",
        )
        # Ideal Clifford unitary followed by the exponentiated error generator.
        gate_dictionary[gate_name] = ComposedOp([
            StaticCliffordOp(pspec.gate_unitaries[gate_name], evotype="stabilizer"),
            ExpErrorgenOp(lindblad_err),
        ])

    # SPAM: one 1-qubit generator, embedded on every qubit and composed.
    prep_rates = random_CPTP_error_generator_rates(
        num_qubits=1,
        errorgen_types=("H", "S", "C", "A"),
        H_params=(0.0, spam_scale),
        SCA_params=(0.0, spam_scale),
        seed=seed + 100,
    )
    prep_err_1q = LindbladErrorgen.from_elementary_errorgens(
        prep_rates,
        parameterization="CPTPLND",
        state_space=QubitSpace(1),
        evotype="stabilizer",
    )
    embedded_prep = [EmbeddedErrorgen(QubitSpace(num_qubits), [q], prep_err_1q) for q in range(num_qubits)]
    composed_prep = ComposedErrorgen(embedded_prep, evotype="stabilizer", state_space=QubitSpace(num_qubits))

    prep_layers = {
        Label("rho0"): ComposedState(
            ComputationalBasisState(zvals=["0"] * num_qubits, evotype="stabilizer"),
            ExpErrorgenOp(composed_prep),
        )
    }
    povm_layers = {
        Label("Mdefault"): ComposedPOVM(
            ExpErrorgenOp(composed_prep),
            ComputationalBasisPOVM(1, evotype="stabilizer", state_space=QubitSpace(1)),
        )
    }

    model = LocalNoiseModel(pspec, gate_dictionary, prep_layers, povm_layers, evotype="stabilizer")
    return model, pspec


def build_random_clifford_circuit(pspec, depth, seed=123):
    """Seeded random Clifford circuit with the 'edgegrab' sampler (same settings as model_builder)."""
    return create_random_circuit(pspec, depth, sampler="edgegrab", samplerargs=[0.4], rand_state=seed)


def propagated_layers(num_qubits, depth):
    """
    Propagate the seeded circuit through the noise model and return the per-layer error generators.

    Each element of the returned list is a dict {LocalStimErrorgenLabel: rate} for one circuit layer.
    These dicts are the inputs to the Magnus commutator sums studied below.
    """
    model, pspec = build_four_sector_clifford_model(
        num_qubits, seed=MODEL_SEED, h_scale=H_SCALE, sca_scale=SCA_SCALE, spam_scale=SPAM_SCALE
    )
    circuit = build_random_clifford_circuit(pspec, depth, seed=CIRCUIT_SEED)
    propagator = ErrorGeneratorPropagator(model)
    return propagator.propagate_errorgens(circuit, include_spam=True, num_workers=1)


def dense_random_layers(num_qubits, num_layers, k_terms, seed):
    """
    Dense random layers over the complete canonical basis (the style used by pyGSTi test_expansions).

    Each layer picks `k_terms` distinct canonical labels across all four sectors and assigns uniform
    rates in [-1e-2, 1e-2]. Returns (layers, number_of_canonical_labels).
    """
    basis = CompleteElementaryErrorgenBasis("PP", QubitSpace(num_qubits), default_label_type="local")
    labels = [_LSE.cast(lbl) for lbl in basis.labels]
    rng = random.Random(seed)
    layers = []
    for _ in range(num_layers):
        chosen = rng.sample(labels, min(k_terms, len(labels)))
        layers.append({lbl: rng.uniform(-1e-2, 1e-2) for lbl in chosen})
    return layers, len(labels)


# ***************************************************************************************************
# Support-aware multiplicity proxies (doc section 3)
# ***************************************************************************************************

def multiplicity_proxies(layers, n_q):
    """
    Return (M_p1, M_p2) for a list of layers on n_q qubits.

    `counts[i, q]` is the number of terms of layer i that act on qubit q (from
    `_layer_support_statistics`). The two proxies are:

        M_p1 = max_q  sum_{j < i} min(c_i[q], c_j[q])         (Order 2 / Order 3 Phase 1)
        M_p2 = max_q  sum_{i=1}^{L-1} c_i[q] + sum_{k=0}^{L-2} c_k[q]   (Order 3 Phase 2)
    """
    _, counts, _ = _layer_support_statistics(layers, n_q)
    num_layers = counts.shape[0]
    if num_layers <= 1:
        return 1.0, 1.0

    # Strict lower triangle of the (i, j) axes: only pairs with j < i contribute.
    strict_lower = np.tril(np.ones((num_layers, num_layers), dtype=bool), k=-1)[:, :, None]
    pairwise_overlap = np.minimum(counts[:, None, :], counts[None, :, :]) * strict_lower
    m_p1 = max(1.0, float(pairwise_overlap.sum(axis=(0, 1)).max()))

    phase2_load = counts[1:].sum(axis=0) + counts[:-1].sum(axis=0)
    m_p2 = max(1.0, float(phase2_load.max()))
    return m_p1, m_p2


def pair_work_estimate(layers, n_q):
    """
    Upper bound on the number of overlapping (i > j) term pairs, used to skip oversized cases.

    sum_{i > j} sum_q c_i[q] * c_j[q]  is approximated by  (|sum_i c_i|^2 - sum_i |c_i|^2) / 2,
    using the per-qubit counts (a bound because overlapping supports are counted per qubit).
    """
    _, counts, _ = _layer_support_statistics(layers, n_q)
    total = counts.sum(axis=0)
    per_layer_sq = (counts * counts).sum(axis=1)
    return float((total * total).sum() - per_layer_sq.sum()) / 2.0


# ***************************************************************************************************
# Exact collision counting (doc section 4)
# ***************************************************************************************************

def _pair_aggregate(e1, v1, e2, v2, identity, weight):
    """
    Aggregated commutator contribution of one term pair, per output label.

    `error_generator_commutator` returns the (label, rate) terms of [e1, e2]. Several terms can land on
    the same label, so they are summed here. Labels whose total is exactly zero are dropped.
    """
    agg = {}
    for lbl, r in error_generator_commutator(e1, e2, weight=weight, identity=identity):
        s = lbl._hashable_string_rep
        agg[s] = agg.get(s, 0.0) + float(r.real)
    return {s: r for s, r in agg.items() if r != 0.0}


def _m2_counts_for_block(layers, i, j, lo, hi, identity):
    """
    Collision counts for the M2 pairs (e1, e2) with e1 in layers[i][lo:hi] and e2 in layers[j].

    For each (i > j, e1, e2) pair with overlapping supports and nonzero weight, the pair counts once
    toward every output label that receives a nonzero aggregated contribution. The `lo:hi` slice lets
    the parallel path split one layer pair into independent blocks.
    """
    counts = {}
    e1_items = list(layers[i].items())[lo:hi]
    e2_items = [(e2, v2, e2.support_mask) for e2, v2 in layers[j].items()]
    for e1, v1 in e1_items:
        m1 = e1.support_mask
        for e2, v2, m2 in e2_items:
            if (m1 & m2) == 0:
                continue
            weight = 0.5 * v1 * v2
            if weight == 0.0:
                continue
            for s in _pair_aggregate(e1, v1, e2, v2, identity, weight):
                counts[s] = counts.get(s, 0) + 1
    return counts


# Worker state for the parallel path. The pool initializer stores the layers once per worker, so only
# small (i, j, lo, hi) tasks cross the process boundary.
_WORKER_LAYERS = None
_WORKER_IDENTITY = None


def _init_m2_worker(layers, identity):
    global _WORKER_LAYERS, _WORKER_IDENTITY
    _WORKER_LAYERS = layers
    _WORKER_IDENTITY = identity


def _m2_counts_task(task):
    i, j, lo, hi = task
    return _m2_counts_for_block(_WORKER_LAYERS, i, j, lo, hi, _WORKER_IDENTITY)


def _m2_tasks(layers, n_chunks_per_pair):
    """Split every (i > j) layer pair into `n_chunks_per_pair` independent blocks over e1."""
    tasks = []
    for i in range(len(layers)):
        n_e1 = len(layers[i])
        if n_e1 == 0:
            continue
        step = max(1, math.ceil(n_e1 / n_chunks_per_pair))
        for j in range(i):
            for lo in range(0, n_e1, step):
                tasks.append((i, j, lo, min(lo + step, n_e1)))
    return tasks


def _collision_stats(values):
    """Summary statistics of the per-label collision counts (labels with count > 0 only)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n_labels": 0, "max": 0.0, "p999": 0.0, "p99": 0.0, "mean": 0.0}
    return {
        "n_labels": int(arr.size),
        "max": float(arr.max()),
        "p999": float(np.percentile(arr, 99.9)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
    }


def count_m2_collisions(layers, n_q, workers=1):
    """
    Exact M2 collision statistics: the max, p99.9, p99, and mean of contributing-pair counts per label.

    With workers > 1 the layer pairs are split across a `SharedWorkerPool`. Each (i, j, e1) pair is
    handled by exactly one task, so the merged counts equal the serial counts.
    """
    m_p1, _ = multiplicity_proxies(layers, n_q)
    identity = "I" * n_q
    if workers > 1:
        tasks = _m2_tasks(layers, n_chunks_per_pair=4 * workers)
        with mpt.SharedWorkerPool(num_workers=workers, prewarm_packages=eprop.EGPROP_PREWARM_PACKAGES,
                                  initializer=_init_m2_worker, initargs=(layers, identity)) as pool:
            partials = pool.map(_m2_counts_task, tasks)
    else:
        partials = [_m2_counts_for_block(layers, i, j, lo, hi, identity)
                    for i, j, lo, hi in _m2_tasks(layers, n_chunks_per_pair=1)]

    counts = {}
    for partial in partials:
        for s, c in partial.items():
            counts[s] = counts.get(s, 0) + c
    stats = _collision_stats(list(counts.values()))
    return _ratio_record(stats, m_p1, suffix="")


def _ratio_record(stats, denom, suffix):
    """Pack collision statistics and the ratio against the proxy denominator."""
    return {
        f"max_collisions{suffix}": stats["max"],
        f"p999_collisions{suffix}": stats["p999"],
        f"p99_collisions{suffix}": stats["p99"],
        f"mean_collisions{suffix}": stats["mean"],
        f"n_labels{suffix}": stats["n_labels"],
        f"k_ratio_max{suffix}": stats["max"] / denom,
        f"k_ratio_p999{suffix}": stats["p999"] / denom,
    }


def _pair_contribution_m3(layer_a, layer_b, identity):
    """Aggregated (per label) contributions of all overlapping pairs with weight v1 * v2 (no 1/2)."""
    out = {}
    for e1, v1 in layer_a.items():
        for e2, v2 in layer_b.items():
            if (e1.support_mask & e2.support_mask) == 0:
                continue
            w = v1 * v2
            if w == 0.0:
                continue
            for s, r in _pair_aggregate(e1, v1, e2, v2, identity, w).items():
                out[s] = out.get(s, 0.0) + r
    return out


def count_m3_phase2_collisions(layers, n_q):
    """
    Exact Order 3 Phase 2 collision statistics (the 2*(L-1) outer commutators).

    Phase 1 builds the untruncated pairwise rows R_i and columns C_k with the same recursion as the
    Magnus Order 3 code (weights 1/12 and 1/6). Phase 2 then pairs every layer m with each outer
    operator and counts, per output label, the distinct (m, e1, e2) triples that land on it.
    """
    identity = "I" * n_q
    num_layers = len(layers)
    if num_layers <= 1:
        return _ratio_record(_collision_stats([]), 1.0, suffix="_p2") | {"m_p2": 1.0}
    _, m_p2 = multiplicity_proxies(layers, n_q)

    label_objects = {}
    for layer in layers:
        for e in layer:
            label_objects.setdefault(e._hashable_string_rep, e)

    pair_contrib = {}
    for i in range(1, num_layers):
        for k in range(i):
            pair_contrib[(i, k)] = _pair_contribution_m3(layers[i], layers[k], identity)

    # Forward recursion: rows R_i (weight 1/12 for the row itself, 1/6 for the running sum).
    row_ops = {}
    held_columns = [{} for _ in range(num_layers)]
    running_row = {}
    for i in range(num_layers):
        row = {}
        for k in range(i):
            for s, r in pair_contrib[(i, k)].items():
                row[s] = row.get(s, 0.0) + r
                held_columns[k][s] = held_columns[k].get(s, 0.0) + r
        if i >= 1:
            op = dict(running_row)
            for s, r in row.items():
                op[s] = op.get(s, 0.0) + (1.0 / 12.0) * r
            row_ops[i] = op
        for s, r in row.items():
            running_row[s] = running_row.get(s, 0.0) + (1.0 / 6.0) * r

    # Backward recursion: columns C_k (signs flipped, as in the Order 3 derivation).
    col_ops = {}
    running_col = {}
    for k in range(num_layers - 2, -1, -1):
        col = held_columns[k]
        op = dict(running_col)
        for s, r in col.items():
            op[s] = op.get(s, 0.0) - (1.0 / 12.0) * r
        col_ops[k] = op
        for s, r in col.items():
            running_col[s] = running_col.get(s, 0.0) - (1.0 / 6.0) * r

    outer_steps = [(i, row_ops[i]) for i in range(1, num_layers)] + \
                  [(k, col_ops[k]) for k in range(num_layers - 2, -1, -1)]

    hits = {}
    for m, op in outer_steps:
        op_items = [(label_objects[s], r, s) for s, r in op.items() if r != 0.0 and s in label_objects]
        for e1, v1 in layers[m].items():
            m1 = e1.support_mask
            e1_key = e1._hashable_string_rep
            for e2, v2, s2 in op_items:
                if (m1 & e2.support_mask) == 0:
                    continue
                weight = v1 * v2
                if weight == 0.0:
                    continue
                agg = _pair_aggregate(e1, v1, e2, v2, identity, weight)
                if agg:
                    hits.setdefault((m, e1_key, s2), set()).update(agg.keys())

    label_counts = {}
    for labels in hits.values():
        for s in labels:
            label_counts[s] = label_counts.get(s, 0) + 1
    stats = _collision_stats(list(label_counts.values()))
    return _ratio_record(stats, m_p2, suffix="_p2") | {"m_p2": m_p2}


# ***************************************************************************************************
# Order 2 Magnus sum with an optional pair pre-filter (doc section 5, --verify-accuracy)
# ***************************************************************************************************

def order2_magnus_sum(layers, identity, pair_cutoff=0.0):
    """
    Aggregated Order 2 Magnus sum  sum_{i > j} 0.5 * v1 * v2 * [e1, e2]  per output label.

    Pairs whose weight |0.5 * v1 * v2| is below `pair_cutoff` are skipped BEFORE the commutator is
    evaluated; this is the pre-filter from section 1. `pair_cutoff = 0.0` gives the exact sum.
    """
    out = {}
    for i in range(len(layers)):
        for j in range(i):
            e2_items = [(e2, v2, e2.support_mask) for e2, v2 in layers[j].items()]
            for e1, v1 in layers[i].items():
                m1 = e1.support_mask
                for e2, v2, m2 in e2_items:
                    if (m1 & m2) == 0:
                        continue
                    weight = 0.5 * v1 * v2
                    if weight == 0.0 or abs(weight) < pair_cutoff:
                        continue
                    for lbl, r in error_generator_commutator(e1, e2, weight=weight, identity=identity):
                        s = lbl._hashable_string_rep
                        out[s] = out.get(s, 0.0) + r
    return out


def verify_accuracy(layers, n_q, t_values=VERIFY_T_VALUES):
    """
    Compare the exact Order 2 sum against the scaled-cutoff sum (section 5).

    For each target accuracy T, the scaled cutoff is T / (4 * sqrt(K_emp * M_p1)). Returns a list of
    records with the worst label error divided by T (values <= 1 meet the target).
    """
    identity = "I" * n_q
    m_p1, _ = multiplicity_proxies(layers, n_q)
    exact = order2_magnus_sum(layers, identity, pair_cutoff=0.0)
    records = []
    for T in t_values:
        cutoff = T / (KAPPA_MAX * math.sqrt(K_EMP * m_p1))
        scaled = order2_magnus_sum(layers, identity, pair_cutoff=cutoff)
        labels = set(exact) | set(scaled)
        worst = max((abs(exact.get(s, 0.0) - scaled.get(s, 0.0)) for s in labels), default=0.0)
        records.append({
            "T": T,
            "pair_cutoff": cutoff,
            "m_p1": m_p1,
            "max_abs_diff_over_T": worst / T,
            "meets_target": (worst / T) <= 1.0,
        })
    return records


# ***************************************************************************************************
# Case runners and suites (doc section 6)
# ***************************************************************************************************

def run_case(meta, layers, n_q, do_m2, do_m3, max_pair_work, workers=1):
    """Measure M2 and/or M3 Phase 2 collision statistics for one set of layers and return a record."""
    rec = dict(meta)
    rec["num_layers"] = len(layers)
    rec["total_terms"] = int(sum(len(layer) for layer in layers))
    if len(layers) <= 1 or rec["total_terms"] == 0:
        rec["m2"] = {"status": "trivial"}
        rec["m3_p2"] = {"status": "trivial"}
        return rec

    m_p1, m_p2 = multiplicity_proxies(layers, n_q)
    rec["m_p1"] = m_p1
    rec["m_p2"] = m_p2
    est = pair_work_estimate(layers, n_q)
    rec["pair_work_estimate_m2"] = est

    if do_m2:
        if est > max_pair_work:
            rec["m2"] = {"status": "skipped_budget", "pair_work_estimate": est}
        else:
            t0 = time.perf_counter()
            rec["m2"] = {"status": "ok", "m_p1": m_p1, **count_m2_collisions(layers, n_q, workers=workers)}
            rec["m2"]["t_s"] = time.perf_counter() - t0
    if do_m3:
        if est > max_pair_work:
            rec["m3_p2"] = {"status": "skipped_budget", "pair_work_estimate": est}
        else:
            t0 = time.perf_counter()
            rec["m3_p2"] = {"status": "ok", **count_m3_phase2_collisions(layers, n_q)}
            rec["m3_p2"]["t_s"] = time.perf_counter() - t0
    return rec


def build_suite_plan(mode):
    """
    Return the list of cases for a mode. Each entry describes one run; nothing is computed here.

    Entry kinds:
      ("propagated", n_q, depth, do_m2, do_m3)
      ("dense", n_q, num_layers, k_terms, do_m2, do_m3)
    """
    plan = []
    if mode == "quick":
        for n_q, depth in QUICK_PROPAGATED:
            plan.append(("propagated", n_q, depth, True, False))
        for num_layers in QUICK_DENSE_2Q_LAYERS:
            for k_terms in DENSE_2Q_KTERMS:
                plan.append(("dense", 2, num_layers, k_terms, True, False))
        return plan

    depths = FULL_PROPAGATED_DEPTHS if mode == "full" else STANDARD_PROPAGATED_DEPTHS
    for n_q in STANDARD_PROPAGATED_QUBITS:
        for depth in depths:
            plan.append(("propagated", n_q, depth, True, True))
    for num_layers in DENSE_2Q_LAYERS:
        for k_terms in DENSE_2Q_KTERMS:
            plan.append(("dense", 2, num_layers, k_terms, True, True))
    if mode == "full":
        for num_layers in DENSE_3Q_LAYERS_FULL:
            for k_terms in DENSE_3Q_KTERMS_FULL:
                plan.append(("dense", 3, num_layers, k_terms, True, False))
    else:
        for num_layers in DENSE_3Q_LAYERS_STANDARD:
            for k_terms in DENSE_3Q_KTERMS_STANDARD:
                plan.append(("dense", 3, num_layers, k_terms, True, False))
    return plan


def run_plan(plan, max_pair_work):
    """Execute a suite plan and return the list of records (one per case)."""
    records = []
    for entry in plan:
        if entry[0] == "propagated":
            _, n_q, depth, do_m2, do_m3 = entry
            meta = {"suite": "A", "label": f"{n_q}q_d{depth}", "num_qubits": n_q, "depth": depth}
            layers = propagated_layers(n_q, depth)
            rec = run_case(meta, layers, n_q, do_m2, do_m3, max_pair_work, workers=1)
        else:
            _, n_q, num_layers, k_terms, do_m2, do_m3 = entry
            base = 101 if n_q == 2 else 201  # distinct, reproducible seed per (n_q, L, k)
            seed = base + 10 * num_layers + k_terms
            layers, n_labels = dense_random_layers(n_q, num_layers, k_terms, seed)
            meta = {"suite": "B", "label": f"{n_q}q_L{num_layers}_k{k_terms}", "num_qubits": n_q,
                    "depth": None, "n_canonical_labels": n_labels, "seed": seed, "k_terms": k_terms}
            rec = run_case(meta, layers, n_q, do_m2, do_m3, max_pair_work, workers=1)
        records.append(rec)
        print(f"  done {rec['label']} ({rec['num_layers']} layers, {rec['total_terms']} terms)", flush=True)
    return records


def run_100q(depths, workers, max_pair_work):
    """
    100-qubit propagated circuits, M2 only. M3 Phase 2 is not computed at this scale.

    With workers > 1 the M2 counting runs on a SharedWorkerPool (layers are sent once per worker).
    """
    records = []
    for depth in depths:
        t0 = time.perf_counter()
        layers = propagated_layers(100, depth)
        m_p1, m_p2 = multiplicity_proxies(layers, 100)
        meta = {"suite": "A", "label": f"100q_d{depth}", "num_qubits": 100, "depth": depth,
                "num_layers": len(layers), "total_terms": int(sum(len(layer) for layer in layers))}
        est = pair_work_estimate(layers, 100)
        if est > max_pair_work:
            m2 = {"status": "skipped_budget", "pair_work_estimate": est}
        else:
            t_count = time.perf_counter()
            m2 = {"status": "ok", "m_p1": m_p1, **count_m2_collisions(layers, 100, workers=workers)}
            m2["t_s"] = time.perf_counter() - t_count
        rec = dict(meta, t_s=time.perf_counter() - t0, m_p1=m_p1, m_p2=m_p2, m2=m2,
                   m3_p2={"status": "not_computed_100q"})
        records.append(rec)
        print(f"  done {rec['label']} ({rec['num_layers']} layers, {rec['total_terms']} terms)", flush=True)
    return records


def _ok_ratios(records, key, ratio_key):
    return [r[key][ratio_key] for r in records if r.get(key, {}).get("status") == "ok"]


def summarize(records):
    """Maximum M2 and M3 Phase 2 ratios over all records, plus the reproduced K_emp."""
    m2_ratios = _ok_ratios(records, "m2", "k_ratio_max")
    p2_ratios = _ok_ratios(records, "m3_p2", "k_ratio_max_p2")
    candidates = [v for v in m2_ratios + p2_ratios]
    k_reproduced = max(candidates) if candidates else None
    worst = None
    if k_reproduced is not None:
        for r in records:
            for key, ratio_key in (("m2", "k_ratio_max"), ("m3_p2", "k_ratio_max_p2")):
                if r.get(key, {}).get("status") == "ok" and r[key][ratio_key] == k_reproduced:
                    worst = {"label": r["label"], "method": key,
                             "max_collisions": r[key].get("max_collisions", r[key].get("max_collisions_p2")),
                             "proxy": r.get("m_p1") if key == "m2" else r.get("m_p2")}
    return {
        "k_ratio_max_m2": max(m2_ratios) if m2_ratios else None,
        "k_ratio_max_m3_p2": max(p2_ratios) if p2_ratios else None,
        "k_emp_reproduced": k_reproduced,
        "k_emp_constant": K_EMP,
        "reproduces_k_emp": (k_reproduced is not None and round(k_reproduced, 3) == K_EMP),
        "attained_at": worst,
        "n_ratios": len(candidates),
    }


def print_markdown(records):
    """Print a Markdown table with one row per case."""
    print()
    print("| case | n_q | L | terms | M_p1 | max M2 | k M2 | M_p2 | max P2 | k P2 | time (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        m2 = r.get("m2", {})
        p2 = r.get("m3_p2", {})
        m2_ok = m2.get("status") == "ok"
        p2_ok = p2.get("status") == "ok"
        t = (m2.get("t_s") or 0.0) + (p2.get("t_s") or 0.0) if (m2_ok or p2_ok) else None
        print("| {label} | {nq} | {L} | {terms} | {mp1} | {m2c} | {m2k} | {mp2} | {p2c} | {p2k} | {t} |".format(
            label=r["label"],
            nq=r["num_qubits"],
            L=r.get("num_layers", "-"),
            terms=r.get("total_terms", "-"),
            mp1=_fmt(r.get("m_p1")),
            m2c=_fmt(m2.get("max_collisions"), "{:.0f}") if m2_ok else m2.get("status", "-"),
            m2k=_fmt(m2.get("k_ratio_max"), "{:.4f}") if m2_ok else "-",
            mp2=_fmt(r.get("m_p2")),
            p2c=_fmt(p2.get("max_collisions_p2"), "{:.0f}") if p2_ok else p2.get("status", "-"),
            p2k=_fmt(p2.get("k_ratio_max_p2"), "{:.4f}") if p2_ok else "-",
            t=_fmt(t, "{:.2f}"),
        ))


def _fmt(value, spec="{:.0f}"):
    return "-" if value is None else spec.format(value)


# ***************************************************************************************************
# Command line interface (doc section 6)
# ***************************************************************************************************

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["quick", "standard", "full"], default="standard",
                        help="quick: few-second smoke check (M2 only); standard: default suites; "
                             "full: adds d=8, 3q L=4 k=150, and parallel 100q d=2,4,8.")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes for 100q M2 counting (default 1; 4 in full mode)")
    parser.add_argument("--max-pair-work", type=float, default=DEFAULT_MAX_PAIR_WORK,
                        help="skip cases whose exact pair-work estimate exceeds this")
    parser.add_argument("--json", metavar="OUT.json", default=None, help="write all records to this file")
    parser.add_argument("--verify-accuracy", action="store_true",
                        help="also run the section 5 check (exact vs scaled cutoff) on 16q d=2")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    workers = args.workers if args.workers is not None else (DEFAULT_FULL_WORKERS if args.mode == "full" else 1)
    t_start = time.perf_counter()

    print(f"Magnus collision multiplicity calibration (mode={args.mode}, workers={workers})", flush=True)
    print(f"Reference: kappa_max = {KAPPA_MAX}, K_emp = {K_EMP}", flush=True)

    print("Suite A/B (small and dense cases):", flush=True)
    records = run_plan(build_suite_plan(args.mode), args.max_pair_work)

    if args.mode != "quick":
        print("Suite A (100q propagated, M2):", flush=True)
        depths = PROPAGATED_100Q_DEPTHS_FULL if args.mode == "full" else PROPAGATED_100Q_DEPTHS_STANDARD
        records.extend(run_100q(depths, workers, args.max_pair_work))

    summary = summarize(records)
    print_markdown(records)
    print()
    print(f"Max M2 ratio:  {summary['k_ratio_max_m2']}")
    print(f"Max P2 ratio:  {summary['k_ratio_max_m3_p2']}")
    print(f"Reproduced K_emp = {summary['k_emp_reproduced']}  (constant {K_EMP};"
          f" reproduces: {summary['reproduces_k_emp']})")
    if summary["attained_at"]:
        print(f"Attained at: {summary['attained_at']}")

    verify = None
    if args.verify_accuracy:
        print("\nAccuracy check (exact vs scaled cutoff) on 16q d=2:", flush=True)
        verify = verify_accuracy(propagated_layers(16, 2), 16)
        for rec in verify:
            print(f"  T={rec['T']:.0e}  cutoff={rec['pair_cutoff']:.3e}  M_p1={rec['m_p1']:.0f}  "
                  f"max|diff|/T = {rec['max_abs_diff_over_T']:.4f}  meets target: {rec['meets_target']}")

    if args.json:
        out = {
            "mode": args.mode,
            "workers": workers,
            "max_pair_work": args.max_pair_work,
            "model": {"model_seed": MODEL_SEED, "circuit_seed": CIRCUIT_SEED, "h_scale": H_SCALE,
                      "sca_scale": SCA_SCALE, "spam_scale": SPAM_SCALE},
            "records": records,
            "summary": summary,
            "verify_accuracy": verify,
            "total_runtime_s": time.perf_counter() - t_start,
        }
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2, default=float)
        print(f"Wrote {args.json}")
    print(f"Total runtime: {time.perf_counter() - t_start:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
