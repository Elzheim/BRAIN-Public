"""Typed, bounded cross-producer use of unchanged TLR joint evidence.

Trusted acquisition supplies physical input identity; tokens cannot authenticate it.
No alignment, voting, learning or fusion is performed. Single-epoch consumers keep
all their original checks. Sessions are single-owner / externally synchronized.
"""
from dataclasses import asdict, dataclass
import hashlib
from brain.tlr_binding import BASIS, grammar, grammar_hash
from brain.tlr_serialization import canonical
from brain.tlr_context_reuse import answer
from brain.tlr_use_contract import (CalibrationEpoch, ContractViolation, _identifier,
    _hash, validate_token, MAX_RECORDS, MAX_RETAINED_BYTES)

SCHEMA='tlr-federated-context-v1'
METADATA_CAP=65536


@dataclass(frozen=True)
class SemanticContract:
    basis: str = BASIS
    address_namespace: str = 'synthetic-four-address-row-major-2x2-v1'
    coordinates: tuple = ((0,0),(0,1),(1,0),(1,1))
    input_units: str = 'declared-carrier-amplitude-times-gain'
    clock: str = 'integer-local-clock0..16-known-reset'
    baseline: str = 'paired-blank'
    query_language: str = 'tlr-five-context-relations-v1'
    observation: str = 'weighted-role-contrasts-passive-receiver-seed2026-v1'

    def __post_init__(self):
        # This version implements one verified physical namespace only. A new
        # mapping requires a new adapter/contract, not renaming address0.
        defaults={k:f.default for k,f in self.__dataclass_fields__.items()}
        if any(getattr(self,k)!=v for k,v in defaults.items()):
            raise ContractViolation('Unsupported physical semantic contract')
        if type(self.coordinates) is not tuple or any(type(c) is not tuple for c in self.coordinates):
            raise ContractViolation('Immutable coordinates required')

    @property
    def identity(self):
        return hashlib.sha256(canonical(dict(**asdict(self),grammar_hash=grammar_hash()))).hexdigest()


@dataclass(frozen=True)
class WitnessKey:
    window: str
    producer: str

    def __post_init__(self):
        _identifier(self.window);_identifier(self.producer)


def erase_sets(sets, erased):
    if erased not in (None,'address','order'):
        raise ContractViolation('Unsupported relation-deletion control')
    if erased is None:return sets
    universe=tuple(sorted(set(map(tuple,grammar()[2].tolist()))))
    if erased=='address':
        return [tuple(j for j in universe if any((j[0]>=0,j[1]>=0,j[2])==
            (v[0]>=0,v[1]>=0,v[2]) for v in labels)) for labels in sets]
    return [tuple(j for j in universe if any(j[:2]==v[:2] for v in labels)) for labels in sets]


class ProducerRegistry:
    def __init__(self, contract, session_id, *, max_records=MAX_RECORDS,
                 max_bytes=MAX_RETAINED_BYTES):
        if not isinstance(contract,SemanticContract):raise ContractViolation('SemanticContract required')
        _identifier(session_id)
        if type(max_records) is not int or not 1<=max_records<=MAX_RECORDS:
            raise ContractViolation('Record budget outside profile')
        if type(max_bytes) is not int or not 1<=max_bytes<=MAX_RETAINED_BYTES:
            raise ContractViolation('Byte budget outside profile')
        self._contract=contract;self._session=session_id
        self._max_records=max_records;self._max_bytes=max_bytes
        self._producers={};self._windows={};self._records={};self._labels={}
        self._invalid=set();self._retained_bytes=0

    @property
    def contract(self):return self._contract

    @property
    def count(self):return len(self._records)

    @property
    def retained_bytes(self):return self._retained_bytes

    def _metadata(self, producers=None, windows=None, invalid=None):
        return canonical(dict(schema=SCHEMA,session_id=self._session,
            semantic_contract=asdict(self._contract),semantic_id=self._contract.identity,
            producers={k:asdict(v) for k,v in (self._producers if producers is None else producers).items()},
            windows=self._windows if windows is None else windows,
            invalidated=sorted(self._invalid if invalid is None else invalid)))

    def metadata(self):return self._metadata()

    def _guard_metadata(self, **changes):
        if len(self._metadata(**changes))>METADATA_CAP:raise ContractViolation('Registry metadata budget exhausted')

    def register(self, producer, epoch, contract):
        _identifier(producer)
        if not isinstance(epoch,CalibrationEpoch) or contract!=self._contract:
            raise ContractViolation('Producer epoch / semantic contract mismatch')
        if producer in self._invalid:raise ContractViolation('Producer invalidated; new session required')
        if producer in self._producers:
            if epoch!=self._producers[producer]:raise ContractViolation('Producer epoch replacement forbidden')
            return
        if any(e.graph_id==epoch.graph_id for e in self._producers.values()):
            raise ContractViolation('Graph identity alias collision')
        if self._producers and epoch.firing_mode!=next(iter(self._producers.values())).firing_mode:
            raise ContractViolation('Mixed firing modes require separate sessions')
        new=dict(self._producers);new[producer]=epoch;self._guard_metadata(producers=new)
        self._producers=new

    def declare_window(self, window, input_hash):
        _identifier(window);_hash(input_hash)
        if window in self._windows:
            if self._windows[window]!=input_hash:raise ContractViolation('Logical window input collision')
            return
        if len(self._windows)>=MAX_RECORDS:raise ContractViolation('Logical window budget exhausted')
        new=dict(self._windows);new[window]=input_hash;self._guard_metadata(windows=new);self._windows=new

    def invalidate(self, producer):
        if producer not in self._producers:raise ContractViolation('Unknown producer')
        new=self._invalid|{producer};self._guard_metadata(invalid=new);self._invalid=new

    def snapshot(self):return tuple(self._records.values())

    def _checked_key(self,key):
        if not isinstance(key,WitnessKey) or key.producer not in self._producers:
            raise ContractViolation('Unknown producer / witness')
        if key.producer in self._invalid:raise ContractViolation('Producer invalidated')
        if key.window not in self._windows:raise ContractViolation('Undeclared logical window')

    def accept(self, key, raw, *, input_hash, observation_hash, use='query_witness'):
        self._checked_key(key);_hash(input_hash)
        if self._windows[key.window]!=input_hash:raise ContractViolation('Physical input identity mismatch')
        if use not in ('query_witness','calibration_check'):raise ContractViolation('Unsupported evidence usage')
        epoch=self._producers[key.producer];row,token=validate_token(raw,epoch,observation_hash)
        envelope=canonical(dict(schema=SCHEMA,semantic_id=self._contract.identity,
            session_id=self._session,window=key.window,producer=key.producer,
            epoch_id=epoch.identity,input_hash=input_hash,use=use,token=token))
        if len(envelope)>8192:raise ContractViolation('Aggregate occurrence envelope exceeds 8192 bytes')
        if key in self._records:
            if self._records[key]!=envelope:raise ContractViolation('Witness collision; implicit revision forbidden')
            return self._records[key]
        if self.count>=self._max_records or self._retained_bytes+len(envelope)>self._max_bytes:
            raise ContractViolation('Retention budget exhausted')
        self._records[key]=envelope
        self._labels[key]=(use,tuple(tuple(v) for v in row['properties']['joint']['values']))
        self._retained_bytes+=len(envelope)
        return envelope

    def joint(self,key):
        self._checked_key(key)
        if key not in self._labels:raise ContractViolation('Unknown witness')
        use,labels=self._labels[key]
        if use!='query_witness':raise ContractViolation('Calibration checks are not context witnesses')
        return labels


class FederatedContext:
    def __init__(self, registry):
        if not isinstance(registry,ProducerRegistry):raise ContractViolation('Checked ProducerRegistry required')
        self._registry=registry

    def query(self, witnesses, question, *, erased=None):
        if not isinstance(witnesses,(list,tuple)) or not 2<=len(witnesses)<=4:
            raise ContractViolation('Context must contain2..4 windows')
        if any(not isinstance(k,WitnessKey) for k in witnesses):raise ContractViolation('Typed witnesses required')
        if len({k.window for k in witnesses})!=len(witnesses):
            raise ContractViolation('One witness per distinct logical window required')
        sets=[self._registry.joint(k) for k in witnesses]
        return answer(erase_sets(sets,erased),question)

    def receipt(self,witnesses,question):
        result=self.query(witnesses,question)
        # Bounded reference receipt, not a duplicate of all source tokens.
        return canonical(dict(schema=SCHEMA,semantic_id=self._registry.contract.identity,
            answer=result,question=question,witnesses=[dict(window=k.window,producer=k.producer,
                envelope_sha256=hashlib.sha256(self._registry._records[k]).hexdigest()) for k in witnesses]))
