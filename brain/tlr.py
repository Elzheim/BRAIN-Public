"""Opt-in finite-domain TLR API, with explicit observed-reference budgets.

Physical177/known-reset contract, immutable snapshots, no learned task head.
The unchanged v1 CheckedBindingReader remains available for 96 references.
"""
import numpy as np
from brain.tlr_binding import encode, property_packet
from brain.tlr_numeric import pareto_indices
from brain.tlr_serialization import array_hash
from brain.tlr_reference_budget import ReferenceBudgetReader, selected_indices
from brain.tlr_use_contract import CalibrationEpoch, ContractViolation
from brain.tlr_federated_context import SemanticContract, ProducerRegistry, WitnessKey
from brain.tlr_candidate_context import CandidateContext, QUESTIONS

PROFILE = 'tlr-finite-calibrated-research-v2'


def observation_snapshot(observation):
    y = np.asarray(observation)
    if (y.dtype != np.float64 or y.shape != (17, 384)
            or not np.isfinite(y).all() or np.any(y[0])):
        raise ContractViolation('Finite FP64 clock0..16 known-reset 384-state observation required')
    y = np.array(y, copy=True, order='C')
    y.flags.writeable = False
    return y


class CalibratedReader:
    """Actual16 or full96, bound to trusted acquisition epoch metadata.

    Retains owned read-only references for one bounded supplement. Metadata
    hashes bind provenance; they do not authenticate physical acquisition.
    """
    def __init__(self, references, epoch, *, budget=16):
        if type(budget) is not int or budget not in (16, 96):
            raise ContractViolation('Explicit actual16/full96 profile required')
        if not isinstance(epoch, CalibrationEpoch):
            raise ContractViolation('CalibrationEpoch required')
        x = np.asarray(references)
        if array_hash(x) != epoch.reference_hash:
            raise ContractViolation('Calibration array hash mismatch')
        x = np.array(x, copy=True, order='C')
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                self._reader = ReferenceBudgetReader(x, selected_indices(budget))
            if any(not np.isfinite(c).all() for c in self._reader.channels):
                raise FloatingPointError('Nonfinite template')
        except (ValueError, TypeError, FloatingPointError) as exc:
            raise ContractViolation('Invalid observed reference snapshot') from exc
        x.flags.writeable = False
        self._references, self.epoch, self.budget = x, epoch, budget

    @property
    def references(self):
        # A read-only view prevents callers re-enabling writes on owned storage.
        view = self._references.view()
        view.flags.writeable = False
        return view

    def read_many(self, observations):
        if not isinstance(observations, (np.ndarray, tuple, list)):
            raise ContractViolation('Explicit bounded observation sequence required')
        if len(observations) > 256:
            raise ContractViolation('Observation batch exceeds256 records')
        if not len(observations):
            raise ContractViolation('Nonempty bounded observation batch required')
        ys = list(observations)
        y = np.stack([observation_snapshot(v) for v in ys])
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                costs = self._reader.costs(y)
            if not np.isfinite(costs).all():
                raise FloatingPointError('Nonfinite cost')
        except (ValueError, FloatingPointError, OverflowError) as exc:
            raise ContractViolation('Numerical range exhausted') from exc
        return [encode(property_packet(pareto_indices(c)),
                       graph_id=self.epoch.graph_id, source_hash=self.epoch.source_hash,
                       reference_hash=self.epoch.reference_hash,
                       observation_hash=array_hash(v)) for c, v in zip(costs, y)]

    def read(self, observation):
        return self.read_many([observation])[0]
