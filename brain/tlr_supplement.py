"""Question-conditional, one-step actual16 ->96 supplement, without fusion.

Single owner or external synchronization. Acquisition callbacks return ONLY the
missing80 reference observations. They never receive query truth/forcing/labels.
All staged readers/registries must validate before a new evidence epoch commits.
"""
from dataclasses import dataclass, replace
import hashlib
import numpy as np
from brain.tlr import CalibratedReader, observation_snapshot
from brain.tlr_binding import decode
from brain.tlr_serialization import canonical, array_hash
from brain.tlr_reference_budget import selected_indices
from brain.tlr_use_contract import ContractViolation, _hash, _identifier, validate_token
from brain.tlr_federated_context import SemanticContract, ProducerRegistry, WitnessKey
from brain.tlr_candidate_context import CandidateContext

MISSING80 = tuple(i for i in range(96) if i not in selected_indices(16))
OBSERVATION_BYTES = 256 * 17 * 384 * 8


class SupplementUnavailable(RuntimeError):
    """Trusted acquisition could not finish. Preserve diagnostics, no auto retry."""


@dataclass(frozen=True)
class Supplement:
    parent_epoch_id: str
    acquisition_id: str
    indices: tuple
    observations: np.ndarray


class Producer:
    def __init__(self, reader, acquisition_id, acquire_missing=None):
        if not isinstance(reader, CalibratedReader):
            raise ContractViolation('Checked calibrated reader required')
        _hash(acquisition_id)
        if acquire_missing is not None and not callable(acquire_missing):
            raise ContractViolation('Callable reference acquisition required')
        self.reader = reader
        self.acquisition_id = acquisition_id
        self.acquire_missing = acquire_missing
        self.attempted = False
        self.unavailable = False
        self._pending = None

    def stage(self):
        if self.reader.budget == 96:
            return self.reader
        if self._pending is not None:
            return self._pending
        if self.attempted:
            raise SupplementUnavailable('Supplement already attempted; explicit resume required')
        if self.acquire_missing is None:
            raise SupplementUnavailable('No supplement acquisition available')
        self.attempted = True
        old = self.reader
        try:
            s = self.acquire_missing(MISSING80, old.epoch, self.acquisition_id)
        except SupplementUnavailable:
            self.unavailable = True
            raise
        if (not isinstance(s, Supplement) or s.parent_epoch_id != old.epoch.identity
                or s.acquisition_id != self.acquisition_id or type(s.indices) is not tuple
                or s.indices != MISSING80):
            raise ContractViolation('Supplement provenance / exact missing80 mismatch')
        x = np.asarray(s.observations)
        if (x.dtype != np.float64 or x.shape != (80, 18, 384)
                or not np.isfinite(x).all() or np.any(x[:, 0])):
            raise ContractViolation('Complete finite known-reset missing80 required')
        refs = np.empty((96, 18, 384), dtype=np.float64)
        refs[list(selected_indices(16))] = old.references
        refs[list(MISSING80)] = x
        epoch = replace(old.epoch, reference_hash=array_hash(refs))
        self._pending = CalibratedReader(refs, epoch, budget=96)
        return self._pending

    def explicit_resume(self):
        if not self.unavailable:
            raise ContractViolation('Only failed acquisition can explicitly resume')
        # The acquisition adapter must resume its durable chunk ledger, not
        # acquire more than the registered80 unique reference specifications.
        self.attempted = False
        self.unavailable = False


class SupplementSession:
    """Bounded observations plus immutable original/current evidence registries.

    Up to two producers,256 occurrences. Old and current versions have separate
    2MiB caps. No unbounded receipt/history collection; callers export receipts.
    Missing observations are allowed for token-only use, but cannot supplement.
    """
    def __init__(self, session_id, producers, *, max_records=256, max_bytes=2 << 20):
        _identifier(session_id)
        if (not isinstance(producers, dict) or not 1 <= len(producers) <= 2
                or any(not isinstance(v, Producer) for v in producers.values())):
            raise ContractViolation('One or two checked producers required')
        for name in producers:
            _identifier(name)
        self._id, self._producers = session_id, dict(producers)
        self._limits = dict(max_records=max_records, max_bytes=max_bytes)
        self._registry = self._new_registry({k:v.reader for k,v in producers.items()})
        self._original = None
        self._observations = {}
        self._data = {}
        self._disagreements = set()
        self._history = {}
        self._closed = False

    def _new_registry(self, readers):
        registry = ProducerRegistry(SemanticContract(), self._id, **self._limits)
        for name, reader in readers.items():
            registry.register(name, reader.epoch, registry.contract)
        return registry

    def _live(self):
        if self._closed:
            raise ContractViolation('Session closed / invalidated')
        if any(v.reader.epoch != self._registry._producers[k] for k,v in self._producers.items()):
            raise ContractViolation('Producer advanced outside this session; explicit new session required')

    @property
    def registry(self):
        return self._registry

    @property
    def observation_bytes(self):
        return sum(v.nbytes for v in self._observations.values())

    def accept(self, key, *, input_hash, observation=None, raw=None,
               observation_hash=None, use='query_witness'):
        self._live()
        if not isinstance(key, WitnessKey) or key.producer not in self._producers:
            raise ContractViolation('Registered typed witness required')
        _hash(input_hash)
        y = observation_snapshot(observation) if observation is not None else None
        oh = array_hash(y) if y is not None else observation_hash
        _hash(oh)
        if observation_hash is not None and oh != observation_hash:
            raise ContractViolation('Observation hash mismatch')
        reader = self._producers[key.producer].reader
        if reader.epoch != self._registry._producers[key.producer]:
            raise ContractViolation('Producer advanced outside this session; explicit new session required')
        if raw is None:
            if y is None:
                raise ContractViolation('Observation or checked token required')
            raw = reader.read(y)
        validate_token(raw, reader.epoch, oh)
        if key in self._data:
            if self._data[key] != (input_hash, oh, use) or self._registry._records[key] != self._envelope(key, raw, input_hash, oh, use):
                raise ContractViolation('Witness collision; implicit revision forbidden')
            return
        # Build the prospective registry first. Rejections never add a window,
        # observation, token or partial record to the live session.
        if y is not None and self.observation_bytes + y.nbytes > OBSERVATION_BYTES:
            raise ContractViolation('Observation buffer budget exhausted')
        old_windows = self._registry._windows
        try:
            self._registry.declare_window(key.window, input_hash)
            self._registry.accept(key, raw, input_hash=input_hash, observation_hash=oh, use=use)
        except BaseException:
            self._registry._windows = old_windows
            raise
        self._data[key] = (input_hash, oh, use)
        if y is not None:
            self._observations[key] = y

    def _envelope(self, key, raw, ih, oh, use):
        reg = self._new_registry({k:v.reader for k,v in self._producers.items()})
        reg.declare_window(key.window, ih)
        return reg.accept(key, raw, input_hash=ih, observation_hash=oh, use=use)

    def query(self, witnesses, question, *, supplement=False, cap=8192):
        self._live()
        initial = CandidateContext(self._registry).query(witnesses, question, cap=cap)
        signature = (tuple(witnesses), question)
        if signature not in self._history and len(self._history) >= 256:
            raise ContractViolation('Query history budget exhausted; explicit new session required')
        old_receipts = {k:hashlib.sha256(self._registry._records[k]).hexdigest() for k in witnesses}
        before_epochs = {k:e.identity for k,e in self._registry._producers.items()}
        requested = sorted({k.producer for k in witnesses
                            if self._producers[k.producer].reader.budget == 16})
        state = 'not_needed'
        final = initial
        if initial['status'] == 'ambiguous' and initial['reason'] == 'empirical_joint_consensus' and requested:
            if not supplement:
                state = 'disabled'
            elif any(key not in self._observations for key in self._data if key.producer in requested):
                state = 'observation_unavailable'
            else:
                state = self._upgrade(requested)
                if state == 'applied':
                    final = CandidateContext(self._registry).query(witnesses, question, cap=cap)
        relevant = any(k in self._disagreements for k in witnesses)
        if relevant:
            values = sorted(set(initial['values']) | set(final['values']), key=str)
            final = dict(status='ambiguous', value=None, values=values,
                         reason='calibration_disagreement')
        if signature not in self._history or (self._history[signature]['status'] != 'unique' and final['status'] == 'unique'):
            import json
            self._history[signature] = json.loads(canonical(final))
        return dict(schema='tlr-question-supplement-v1', question=question,
                    initial_answer=initial, answer=final, supplement_status=state,
                    calibration_disagreement=relevant, before_epochs=before_epochs,
                    after_epochs={k:e.identity for k,e in self._registry._producers.items()},
                    supersedes=[dict(window=k.window, producer=k.producer, old_sha256=old_receipts[k],
                        new_sha256=hashlib.sha256(self._registry._records[k]).hexdigest()) for k in witnesses
                        if old_receipts[k] != hashlib.sha256(self._registry._records[k]).hexdigest()],
                    operation_cap=cap,
                    evidence_receipt_sha256=hashlib.sha256(canonical(dict(cap=cap, answer=final,
                        evidence=CandidateContext(self._registry).receipt(witnesses, question).decode()))).hexdigest())

    def _upgrade(self, requested):
        staged = {k:v.reader for k,v in self._producers.items()}
        try:
            for name in requested:
                staged[name] = self._producers[name].stage()
        except SupplementUnavailable:
            return 'acquisition_unavailable'
        reg = self._new_registry(staged)
        newraw = {}
        for producer in requested:
            keys = [k for k in self._data if k.producer == producer]
            values = staged[producer].read_many([self._observations[k] for k in keys])
            newraw.update(zip(keys, values))
        disagreements = set(self._disagreements)
        for window, ih in self._registry._windows.items():
            reg.declare_window(window, ih)
        import json
        for key, envelope in self._registry._records.items():
            oldraw = canonical(json.loads(envelope)['token'])
            raw = newraw.get(key, oldraw)
            oldrow, _ = decode(oldraw)
            row, _ = decode(raw)
            if any(v['status'] == 'unique' and row['properties'][p]['values'] != v['values']
                   for p, v in oldrow['properties'].items()):
                disagreements.add(key)
            ih, oh, use = self._data[key]
            reg.accept(key, raw, input_hash=ih, observation_hash=oh, use=use)
        # All validation above is staged. No partial epoch/token commit.
        for (keys, question), previous in self._history.items():
            if previous['status'] == 'unique':
                current = CandidateContext(reg).query(keys, question)
                if current['status'] != 'unique' or current['value'] != previous['value']:
                    disagreements.update(keys)
        if self._original is None:
            self._original = self._registry
        self._registry, self._disagreements = reg, disagreements
        for name in requested:
            self._producers[name].reader = staged[name]
            self._producers[name]._pending = None
        return 'applied'

    def close(self):
        self._closed = True
        self._observations.clear()
        self._data.clear()
        self._original = None
        self._registry = None
        self._producers.clear()
        self._disagreements.clear()
        self._history.clear()
