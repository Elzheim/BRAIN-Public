"""Grammar, property packets and tokens, byte-compatible with the reference encoder."""
import base64
import copy
import hashlib
import json

import numpy as np

from .validation import mark, seal
from .workers import thread_map

BASIS = 'binding_temporal_uv_v1'
SCHEMA = 'tlr-binding-context-v1'
CAP = 8192


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def array_hash(x):
    """sha256 of (dtype, shape) then the data. Hashing the buffer directly lets threads share the work."""
    a = np.ascontiguousarray(x)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.reshape(-1))
    return h.hexdigest()


def array_hashes(arrays, threads=None):
    return thread_map(array_hash, arrays, threads)


def _grammar():
    atoms = tuple((f, a, t, amp) for f in (0, 1) for a in range(4) for t in range(2, 6) for amp in (.5, 1.))
    indices, labels = [(0, 0)], [(-1, -1, -1)]
    for i, (f, a, _, _) in enumerate(atoms, 1):
        indices.append((i, 0))
        labels.append((a, -1, -1) if f == 0 else (-1, a, -1))
    for i, u in enumerate(atoms, 1):
        if u[0] != 0:
            continue
        for j, v in enumerate(atoms, 1):
            if v[0] != 1 or u[1] == v[1]:
                continue
            indices.append((i, j))
            labels.append((u[1], v[1], 0 if u[2] < v[2] else 1 if u[2] == v[2] else 2))
    return atoms, mark(np.asarray(indices, dtype=np.int64)), seal(np.asarray(labels, dtype=np.int8))


ATOMS, CANDIDATES, LABELS = _grammar()
GRAMMAR_HASH = digest(dict(basis=BASIS, atoms=ATOMS, indices=CANDIDATES.tolist(), labels=LABELS.tolist()))
_PACKETS = {}
_SKELETONS = {}
# Clearing a full cache only costs recomputation, and a long check run must not grow without bound.
PACKET_LIMIT = 16384
SKELETON_LIMIT = 16384
_HOLE = '@OBSERVATION@'


def property_packet(ids):
    """Consensus across a frontier, as a fresh packet the caller may change."""
    return copy.deepcopy(_packet(tuple(int(i) for i in ids)))


def _packet(key):
    """The shared packet, which only this module reads. Cached because most queries share few frontiers."""
    cached = _PACKETS.get(key)
    if cached is not None:
        return cached
    if not key or len(set(key)) != len(key) or min(key) < 0 or max(key) >= len(LABELS):
        raise ValueError('Unique in-range candidate ids required')
    order = np.sort(np.asarray(key, dtype=np.int64))
    lab = LABELS[order]
    rows = dict(u_address=lab[:, 0:1], v_address=lab[:, 1:2],
                presence=((lab[:, 0] >= 0).astype(int)+2*(lab[:, 1] >= 0))[:, None],
                binding=lab[:, :2], order=lab[:, 2:3], joint=lab)
    props = {}
    for name, values in rows.items():
        choices = sorted(set(map(tuple, values.tolist())))
        choices = [v[0] if len(v) == 1 else list(v) for v in choices]
        props[name] = dict(status='conflict' if not choices else 'unique' if len(choices) == 1 else 'ambiguous',
                           value=choices[0] if len(choices) == 1 else None, values=choices)
    bits = np.zeros(len(CANDIDATES), dtype=np.uint8)
    bits[order] = 1
    packet = dict(hypothesis_ids=order.tolist(), candidates=len(order), properties=props, status=props['joint']['status'],
                  bitset=base64.b64encode(np.packbits(bits, bitorder='little').tobytes()).decode())
    if len(_PACKETS) >= PACKET_LIMIT:
        _PACKETS.clear()
    _PACKETS[key] = packet
    return packet


def _serialize(ids, graph_id, source_hash, reference_hash, observation_hash):
    packet = _packet(ids)
    token = dict(schema=SCHEMA, algorithm='TLR-binding-channel-SSE-Pareto-v1', basis=BASIS, grammar_hash=GRAMMAR_HASH,
                 graph_id=graph_id, source_hash=source_hash, reference_hash=reference_hash, observation_hash=observation_hash,
                 external_addresses=4, address_axis='row-major-2x2', source_nodes=64, publication_width=128, receiver_states=384,
                 observation_window=[0, 16], available_clock=16, eof=True, semantic_complete=False, revision=0,
                 hypothesis_count=len(CANDIDATES), bitset=packet['bitset'], properties=packet['properties'],
                 status=packet['status'], uncertainty='empirical_frontier_not_confidence_set')
    return canonical(token)


def encode(ids, *, graph_id, source_hash, reference_hash, observation_hash):
    """A token differs from its neighbours only in the observation hash, so serialize the rest once."""
    # An array's bytes make a much cheaper key than a tuple of ints. The element type goes along: bytes alone could be two different arrays.
    identity = (ids.dtype.str, ids.tobytes()) if type(ids) is np.ndarray else tuple(int(i) for i in ids)
    key = (identity, graph_id, source_hash, reference_hash)
    parts = _SKELETONS.get(key)
    if parts is None:
        parts = _serialize(tuple(int(i) for i in ids), graph_id, source_hash, reference_hash, _HOLE).split(_HOLE.encode())
        if len(_SKELETONS) >= SKELETON_LIMIT:
            _SKELETONS.clear()
        _SKELETONS[key] = parts
    # Anything JSON would escape, and a hole that also appears in another field, take the full path.
    if len(parts) == 2 and observation_hash.isascii() and observation_hash.isalnum():
        raw = parts[0]+observation_hash.encode()+parts[1]
    else:
        raw = _serialize(tuple(int(i) for i in ids), graph_id, source_hash, reference_hash, observation_hash)
    if len(raw) > CAP:
        raise ValueError('Aggregate token overflow')
    return raw


def graph_fingerprint(graph, mask):
    arrays = {k: array_hash(getattr(graph, k)) for k in ('area', 'role', 'group', 'local', 'sign', 'input_active', 'source',
                                                         'target', 'port', 'tag', 'multiplicity', 'weight', 'distance')}
    return digest(dict(config=graph.config, arrays=arrays, mask=array_hash(mask)))
