"""Checked research-use boundary for the unchanged finite-window binding TLR.

This module binds trusted acquisition metadata, not latent input truth. It does
not detect arbitrary out-of-domain signals or turn Pareto agreement into certainty.
No persistence, streaming revisions, automatic graph mutation tracking or truth
commit API is provided. Consumer state is single-owner / externally synchronized.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import re
import numpy as np
from brain.tlr_binding import BASIS, CAP, BindingReader, decode, encode
from brain.tlr_serialization import array_hash, canonical

PROFILE = 'tlr-reversible-research-use-v1'
DOMAIN = 'binding-177-known-reset-paired-blank-v1'
MAX_RECORDS = 256
MAX_RETAINED_BYTES = MAX_RECORDS * CAP


class ContractViolation(ValueError):
    """Rejected operation: no evidence was added or silently evicted."""


def _identifier(value):
    if not isinstance(value, str) or not value or len(value.encode('utf-8')) > 128:
        raise ContractViolation('Identifier must be 1..128 UTF-8 bytes')
    return value


def _hash(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ContractViolation('Canonical SHA256 required')
    return value


@dataclass(frozen=True)
class CalibrationEpoch:
    graph_id: str
    graph_fingerprint: str
    source_hash: str
    reference_hash: str
    firing_mode: str
    domain: str = DOMAIN

    def __post_init__(self):
        _identifier(self.graph_id)
        for key in ('graph_fingerprint', 'source_hash', 'reference_hash'):
            _hash(getattr(self, key))
        if self.firing_mode not in ('softsign', 'tanh') or self.domain != DOMAIN:
            raise ContractViolation('Unsupported operating domain or firing mode')

    @property
    def identity(self):
        return hashlib.sha256(canonical(asdict(self))).hexdigest()


def validate_token(raw, epoch, observation_hash):
    """Check a token against trusted expected metadata, not its self-assertions."""
    _hash(observation_hash)
    try:
        row, token = decode(raw)
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError) as exc:
        raise ContractViolation('Malformed or incompatible TLR token') from exc
    expected = dict(graph_id=epoch.graph_id, source_hash=epoch.source_hash,
                    reference_hash=epoch.reference_hash, observation_hash=observation_hash)
    if any(token[k] != v for k, v in expected.items()):
        raise ContractViolation('Observation / source / graph / calibration mismatch')
    return row, token


class BoundedEvidenceConsumer:
    """Append-only reversible evidence; duplicate replay is idempotent.

    Same observation in two occurrence IDs remains two events. Caller marks epoch
    invalid before using observations after graph/port/calibration changes.
    Caps count complete retained canonical envelopes, not just inner tokens.
    """
    def __init__(self, epoch, stream_id, *, max_records=MAX_RECORDS,
                 max_bytes=MAX_RETAINED_BYTES):
        if not isinstance(epoch, CalibrationEpoch):
            raise ContractViolation('CalibrationEpoch required')
        _identifier(stream_id)
        if type(max_records) is not int or not 1 <= max_records <= MAX_RECORDS:
            raise ContractViolation('Record budget outside profile')
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_RETAINED_BYTES:
            raise ContractViolation('Byte budget outside profile')
        self._epoch = epoch
        self._stream_id = stream_id
        self._max_records = max_records
        self._max_bytes = max_bytes
        self._records = {}
        self._retained_bytes = 0
        self._invalidated = False

    @property
    def epoch(self):
        return self._epoch

    @property
    def count(self):
        return len(self._records)

    @property
    def retained_bytes(self):
        return self._retained_bytes

    def invalidate(self):
        self._invalidated = True

    def snapshot(self):
        return tuple(self._records.values())  # immutable canonical bytes

    def accept(self, raw, *, occurrence_id, observation_hash):
        if self._invalidated:
            raise ContractViolation('Calibration epoch invalidated; create a new session')
        _identifier(occurrence_id)
        _, token = validate_token(raw, self._epoch, observation_hash)
        envelope = canonical(dict(profile=PROFILE, epoch_id=self._epoch.identity,
            stream_id=self._stream_id, occurrence_id=occurrence_id,
            use='reversible_evidence_only', token=token))
        if len(envelope) > CAP:
            raise ContractViolation('Aggregate occurrence envelope exceeds 8192 bytes')
        if occurrence_id in self._records:
            if self._records[occurrence_id] != envelope:
                raise ContractViolation('Occurrence ID collision; implicit revision forbidden')
            return self._records[occurrence_id]
        if self.count >= self._max_records or self._retained_bytes + len(envelope) > self._max_bytes:
            raise ContractViolation('Retention budget exhausted; explicit drain/new session required')
        self._records[occurrence_id] = envelope
        self._retained_bytes += len(envelope)
        return envelope


class CheckedBindingReader:
    """FP64 finite known-reset boundary; no query label or forcing input."""
    def __init__(self, references, epoch):
        if not isinstance(epoch, CalibrationEpoch):
            raise ContractViolation('CalibrationEpoch required')
        ref = np.asarray(references)
        if array_hash(ref) != epoch.reference_hash:
            raise ContractViolation('Calibration array hash mismatch')
        try:
            self._reader = BindingReader(ref)
        except (ValueError, TypeError) as exc:
            raise ContractViolation('Invalid calibration array') from exc
        self.epoch = epoch

    def read(self, observation):
        y = np.asarray(observation)
        if y.dtype != np.float64 or y.shape != (17, 384):
            raise ContractViolation('Exactly FP64 clock0..16, 384 ordered states required')
        if not np.isfinite(y).all() or np.any(y[0]):
            raise ContractViolation('Finite known-reset observation required')
        # The immutable snapshot is also the exact array hashed for provenance.
        y = np.array(y, copy=True, order='C')
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                costs = self._reader.costs(y[None])
            if not np.isfinite(costs).all():
                raise FloatingPointError('Nonfinite cost')
        except (FloatingPointError, OverflowError, ValueError) as exc:
            raise ContractViolation('Numerical range exhausted') from exc
        from brain.tlr_binding import property_packet
        from brain.tlr_numeric import pareto_indices
        row = property_packet(pareto_indices(costs[0]))
        return encode(row, graph_id=self.epoch.graph_id, source_hash=self.epoch.source_hash,
            reference_hash=self.epoch.reference_hash, observation_hash=array_hash(y))
