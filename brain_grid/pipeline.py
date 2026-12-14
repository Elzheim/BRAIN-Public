"""One full request: source -> tap -> receiver -> read -> token, for two producer graphs."""
import hashlib
import time
import warnings

import numpy as np

from .identity import execution, execution_hash, source_identity
from . import model as m
from .reader import CertifiedReader, query_channels, reference_peaks, templates_from_references
from .tokens import array_hash, array_hashes, encode, graph_fingerprint
from .workers import thread_map


def load_backend(name='auto', threads=None, log=None):
    """auto prefers the native kernels and says so loudly when it has to fall back."""
    from .native import BuildError, NativeBackend
    from .numpy_backend import NumpyBackend
    if name == 'numpy':
        return NumpyBackend(threads)
    if name not in ('auto', 'native'):
        raise ValueError('This research edition supports native and NumPy CPU backends only')
    try:
        return NativeBackend(threads)
    except (BuildError, OSError) as exc:
        if name == 'native':
            raise
        message = 'native kernels unavailable, using the much slower NumPy backend: '+str(exc).splitlines()[0]
        if log:
            log('WARNING: '+message)
        else:
            warnings.warn(message)
        return NumpyBackend(threads)


class Bank:
    """One producer graph and its compiled operators; acquisitions reuse them."""

    def __init__(self, seed, mode, backend, mask_rule='guarded', inputs='error'):
        self.seed, self.mode, self.backend = seed, mode, backend
        self.graph, self.mask = m.within_role_graph(seed, mask_rule)
        self.op = m.Operators(self.graph, self.mask, mode, inputs)
        self.stats = dict(source_steps=0, receiver_steps=0, naive_source_steps=0, publication_peak=0.)

    def _note(self, stats, nodes, naive):
        certificate = m.receiver_certificate(stats['publication_peak'])
        if not certificate['certified'] or not stats['publication_peak'] > 0:
            raise RuntimeError(f'Receiver no-clipping certificate failed: {certificate}')
        for key in ('source_steps', 'receiver_steps'):
            self.stats[key] += stats[key]
        self.stats['naive_source_steps'] += naive
        self.stats['publication_peak'] = max(self.stats['publication_peak'], stats['publication_peak'])
        self.stats['forest_nodes'] = self.stats.get('forest_nodes', 0)+nodes
        self.stats['certificate_margin'] = min(self.stats.get('certificate_margin', np.inf), certificate['margin'])

    def acquire(self, panels, joined=False, forest=None):
        """Returns per panel: y(valid, H+1, 384) = response minus paired blank. joined: one array.

        A forest depends on the panels and not the graph, so callers may share one across banks.
        """
        flat = getattr(self.backend, 'acquire_panels', None)
        if flat:
            out, stats = flat(self.op, panels, joined)
            self._note(stats, stats['lanes'], sum(16*p.horizon*(len(p.forcing)+1) for p in panels))
            return out
        forest = forest or m.build_forest(panels)
        response, stats = self.backend.run_forest(self.op, forest)
        self._note(stats, len(forest['parent']), forest['naive_source_steps'])
        out = []
        for panel, position in zip(panels, forest['positions']):
            rows = response[position, :panel.horizon+1]
            out.append(rows[1:]-rows[:1])
        return np.concatenate(out) if joined else out


def request_panels(block):
    forcing_check, forcing_query = m.check_panel(), m.query_panel()
    references = m.reference_panels(tuple(range(96)), block['reference_seed'], 'references')
    observed = [m.Panel(forcing_check, block['check_seed'], 93, m.QUERY_HORIZON, 'check'),
                m.Panel(forcing_query, block['background_seeds'][0], 91, m.QUERY_HORIZON, 'query0'),
                m.Panel(forcing_query, block['background_seeds'][1], 91, m.QUERY_HORIZON, 'query1')]
    return references, observed


class Session:
    """Reference warm-up once per graph and mode, then requests that read only observations.

    References are deterministic, so reusing them changes the time and nothing else: a request's
    tokens equal run_request's byte for byte. run_request is a fresh Session's warm-up plus one request.
    """

    def __init__(self, block=None, mode='softsign', backend=None, source_hash=None, mask_rule='guarded', inputs='error'):
        self.block = m.DEFAULT_BLOCK if block is None else block
        self.mode = mode
        if mask_rule not in m.MASK_RULES or inputs not in m.INPUT_POLICIES:
            raise ValueError('Unknown mask rule or input policy')
        # legacy reproduces every sealed result. guarded redraws a mask that cuts an address off.
        self.mask_rule, self.inputs = mask_rule, inputs
        self.backend = backend or load_backend('native')
        self.threads = self.backend.threads
        self.execution = execution(self.backend, np.__version__)
        self.implementation_hash = self.execution['implementation_hash']
        # Unless told otherwise, tokens state what produced them: this source, library and precision.
        self.source_hash = execution_hash(self.execution) if source_hash is None else source_hash
        if not isinstance(self.source_hash, str) or len(self.source_hash) != 64 or any(c not in '0123456789abcdef' for c in self.source_hash):
            raise ValueError('Source SHA256 required')
        self.references, self.observed, self.graphs = None, None, {}

    def warm_up(self, prepare=True, capture=False):
        """Graphs, reference acquisition, reader tables and reference hashes.

        prepare also creates the observation buffers, which only pays off when requests follow.
        capture records their launches now instead of after repeated use.
        """
        timing = dict(graph=0., acquire=0., read=0., tokens=0.)
        begin = time.perf_counter()
        self.references, self.observed = request_panels(self.block)
        timing['graph'] += time.perf_counter()-begin
        begin = time.perf_counter()
        ready = getattr(self.backend, 'prepare_panels', None)
        forest = None if getattr(self.backend, 'acquire_panels', None) else m.build_forest(self.references)
        timing['acquire'] += time.perf_counter()-begin
        for name, seed in zip(('A', 'B'), self.block['graphs']):
            begin = time.perf_counter()
            bank = Bank(seed, self.mode, self.backend, self.mask_rule, self.inputs)
            fingerprint = graph_fingerprint(bank.graph, bank.mask)
            timing['graph'] += time.perf_counter()-begin

            begin = time.perf_counter()
            refs96 = np.empty((96, 18, 384))
            for panel, y in zip(self.references, bank.acquire(self.references, forest=forest)):
                refs96[list(panel.indices)] = y
            refs16 = refs96[list(m.selected_indices(16))]
            # Second line of defence: an address that gives no calibration response at all cannot be read,
            # whatever the reason. The mask check above only knows about the mask.
            peaks = reference_peaks(refs96)
            silent = tuple(a for a in range(len(peaks)) if not peaks[a] > 0)
            if silent and self.inputs != 'ignore':
                message = f'Calibration found no response at address(es) {list(silent)} of graph seed {seed}'
                if self.inputs == 'error':
                    raise RuntimeError(message)
                warnings.warn(message, m.InputReachabilityWarning)
            if prepare and ready:
                ready(bank.op, self.observed, capture)
            timing['acquire'] += time.perf_counter()-begin

            begin = time.perf_counter()
            refs = {16: refs16, 96: refs96}
            readers = dict(zip(refs, thread_map(lambda budget: CertifiedReader(templates_from_references(refs[budget], budget), self.backend), refs, self.threads)))
            timing['read'] += time.perf_counter()-begin

            begin = time.perf_counter()
            hashes = {budget: array_hash(values) for budget, values in refs.items()}
            timing['tokens'] += time.perf_counter()-begin
            self.graphs[name] = dict(bank=bank, fingerprint=fingerprint, graph_id=f'closeout/{fingerprint}/{self.mode}',
                                     refs=refs, readers=readers, reference_hash=hashes,
                                     inputs=dict(mask_rule=self.mask_rule, edges=bank.op.input_edges.tolist(), cut_off=list(bank.op.cut_off),
                                                 reference_peak=[float(v) for v in peaks], silent=list(silent)))
        return timing

    def request(self, panels=None, keep_arrays=False):
        """Acquire, read and tokenize observations (default: the request's check and two query panels)."""
        if not self.graphs:
            raise RuntimeError('Call warm_up() first')
        panels = self.observed if panels is None else panels
        timing = dict(graph=0., acquire=0., read=0., tokens=0.)
        producers = {}
        begin = time.perf_counter()
        forest = None if getattr(self.backend, 'acquire_panels', None) else m.build_forest(panels)
        timing['acquire'] += time.perf_counter()-begin
        for name, graph in self.graphs.items():
            begin = time.perf_counter()
            observed = graph['bank'].acquire(panels, joined=True, forest=forest)
            timing['acquire'] += time.perf_counter()-begin

            begin = time.perf_counter()
            queries = query_channels(observed, self.threads)
            frontiers, stats = {}, {}
            for budget, reader in graph['readers'].items():
                frontiers[budget] = reader.read_channels(queries)
                stats[budget] = reader.last_stats
            timing['read'] += time.perf_counter()-begin

            begin = time.perf_counter()
            hashes = array_hashes(observed, self.threads)
            tokens = {budget: [encode(ids, graph_id=graph['graph_id'], source_hash=self.source_hash, reference_hash=graph['reference_hash'][budget],
                                      observation_hash=h) for ids, h in zip(frontiers[budget], hashes)] for budget in frontiers}
            timing['tokens'] += time.perf_counter()-begin
            bank = graph['bank']
            producers[name] = dict(graph_id=graph['graph_id'], fingerprint=graph['fingerprint'], tokens16=tokens[16], tokens96=tokens[96],
                                   frontiers16=frontiers[16], frontiers96=frontiers[96], stats=bank.stats, read_stats=stats,
                                   inputs=graph['inputs'])
            if keep_arrays:
                producers[name].update(refs16=graph['refs'][16], refs96=graph['refs'][96], observed=observed, graph=bank.graph, mask=bank.mask)
        if source_identity() != self.implementation_hash:
            raise RuntimeError('Batch engine source changed during the session')
        return dict(profile=self.execution['profile'], source_hash=self.source_hash, implementation_hash=self.implementation_hash, execution=self.execution,
                    device=getattr(self.backend, 'device', 'cpu'), block=self.block, mode=self.mode, backend=self.backend.name, threads=self.threads,
                    producers=producers, timing=timing)


def run_request(block=None, mode='softsign', backend=None, source_hash=None, keep_arrays=False, mask_rule='guarded', inputs='error'):
    """Everything the reference job acquires and reads: 964 episodes, 1544 tokens."""
    start = time.perf_counter()
    session = Session(block, mode, backend, source_hash, mask_rule, inputs)
    warm = session.warm_up(prepare=False)
    result = session.request(keep_arrays=keep_arrays)
    for key, value in warm.items():
        result['timing'][key] += value
    result['timing']['total'] = time.perf_counter()-start
    return result


def tokens_digest(result):
    digest = hashlib.sha256()
    for name in sorted(result['producers']):
        for budget in ('tokens16', 'tokens96'):
            for raw in result['producers'][name][budget]:
                digest.update(raw)
    return digest.hexdigest()
