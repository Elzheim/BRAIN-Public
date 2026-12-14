"""Self-tests that need only NumPy. Agreement with real BRAIN is `python -m brain_grid verify`."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from brain_grid import model as m
from brain_grid.native import BuildError, NativeBackend
from brain_grid.numpy_backend import NumpyBackend
from brain_grid.pipeline import Bank, run_request, tokens_digest
from brain_grid.reader import (CertifiedReader, ChannelTable, certified_survivors, channel_variables, direct_costs, pareto_indices,
                                 templates_from_references)
from brain_grid.tokens import CANDIDATES, LABELS, canonical, encode, property_packet

FIXTURE = 'f'*64
try:
    NATIVE = NativeBackend()
except (BuildError, OSError) as exc:
    NATIVE = None
    print('Native tests skipped:', exc)
BLOCK = m.DEFAULT_BLOCK
SEED = BLOCK['graphs'][0]


def backends():
    return [NumpyBackend()]+([NATIVE] if NATIVE else [])


def small_panels():
    query = m.query_panel()
    return [m.Panel(query[[0, 1, 2, 40, 41, 100, 176]], BLOCK['background_seeds'][0], 91, m.QUERY_HORIZON),
            m.Panel(m.check_panel()[::5], BLOCK['reference_seed'], 0, m.REFERENCE_HORIZON)]


def structured_atoms(rng, dimension=3264):
    atoms = np.zeros((65, dimension))
    for i in range(1, 65):
        start = rng.integers(400, 1200)
        atoms[i, start:] = rng.normal(0., 1., dimension-start)*np.exp(-np.arange(dimension-start)/300)
    return atoms


def full_frontier(x0, x1, a0, a1, q):
    return pareto_indices(np.column_stack((direct_costs(x0[q:q+1], a0, CANDIDATES)[0], direct_costs(x1[q:q+1], a1, CANDIDATES)[0])))


class FakeTemplates:
    """Lets the reader tests feed channel data directly."""

    def __init__(self, a0, a1, backend):
        self.reader = CertifiedReader.__new__(CertifiedReader)
        self.reader.backend = backend
        self.reader.tables = (ChannelTable(a0, CANDIDATES), ChannelTable(a1, CANDIDATES))
        self.reader.error_coefficient = (2*a0.shape[1]+128)*2.0**-53
        self.reader.residual_slack = (2*a0.shape[1]+64)*2.0**-53

    def frontiers(self, x0, x1):
        counts, frontier, _, _ = self.reader.backend.frontier(self.reader.tables, (np.ascontiguousarray(x0), np.ascontiguousarray(x1)),
                                                              self.reader.error_coefficient, self.reader.residual_slack)
        return [frontier[q, :counts[q]] for q in range(len(x0))]


class GrammarAndPanels(unittest.TestCase):
    def test_counts(self):
        self.assertEqual((len(CANDIDATES), len(LABELS)), (833, 833))
        self.assertEqual(len(m.reference_specs()), 96)
        self.assertEqual(len(m.selected_indices(16)), 16)
        self.assertEqual(len(m.MISSING80), 80)
        self.assertEqual(m.query_panel().shape, (177, 8, 4))
        self.assertEqual(m.check_panel().shape, (32, 8, 4))

    def test_blank_row_is_all_zero(self):
        self.assertFalse(np.any(m.query_panel()[0]))

    def test_inputs_match_formula(self):
        panel = m.Panel(m.query_panel()[1:3], 7, 3, 16)
        base = m.background(7, 3)
        x = panel.inputs()
        self.assertTrue(np.array_equal(x[0], base))
        self.assertTrue(np.array_equal(x[2], base+m.GAIN*m.query_panel()[2]))
        self.assertAlmostEqual(float(np.linalg.norm(base, axis=1)[0]), m.NOISE_L2)


class Graph(unittest.TestCase):
    def test_shape_and_determinism(self):
        graph, mask = m.within_role_graph(SEED)
        again, mask2 = m.within_role_graph(SEED)
        self.assertEqual((graph.nodes, graph.edges), (64, 576))
        self.assertTrue(np.array_equal(graph.target, again.target) and np.array_equal(mask, mask2))
        self.assertEqual(mask.dtype, bool)

    def test_shuffle_keeps_roles_and_degrees(self):
        base = m.potential_graph(SEED)
        mask = np.random.default_rng(SEED+m.MASK_SEED_OFFSET).random(base.edges) < m.MASK_PROBABILITY
        other = m.shuffle_within_roles(base, mask, SEED+m.SWAP_SEED_OFFSET)
        self.assertTrue(np.array_equal(base.role[base.target], other.role[other.target]))
        self.assertTrue(np.array_equal(np.bincount(base.target, minlength=64), np.bincount(other.target, minlength=64)))
        self.assertFalse(np.array_equal(base.target, other.target))

    def test_layout_dimensions(self):
        neighbors, bridges, delays = m.receiver_layout(m.within_role_graph(SEED)[0])
        self.assertEqual(neighbors.shape, (3, 2, 128))
        self.assertEqual(bridges.shape, (3, 128))
        self.assertEqual(delays.shape, (128,))
        self.assertTrue(set(delays.tolist()) <= {0, 1, 2, 3})


class Certificate(unittest.TestCase):
    def test_small_publications_are_certified(self):
        self.assertTrue(m.receiver_certificate(.3)['certified'])

    def test_large_publications_are_refused(self):
        self.assertFalse(m.receiver_certificate(5.)['certified'])

    def test_margin_shrinks_with_peak(self):
        self.assertGreater(m.receiver_certificate(.1)['margin'], m.receiver_certificate(.5)['margin'])


class Forest(unittest.TestCase):
    def test_prefix_tree_merges_lanes(self):
        forest = m.build_forest(small_panels())
        self.assertLess(len(forest['parent']), 2*16)
        self.assertEqual(int(forest['first'].min()), 0)
        for parent, start in zip(forest['parent'], forest['start']):
            if parent >= 0:
                self.assertEqual(forest['end'][parent], start)

    @unittest.skipUnless(NATIVE, 'native kernels unavailable')
    def test_sharing_prefixes_keeps_every_bit(self):
        panels = small_panels()
        shared = Bank(SEED, 'softsign', NATIVE).acquire(panels)
        separate = [Bank(SEED, 'softsign', NATIVE).acquire([m.Panel(p.forcing[[i]], p.seed, p.repeat, p.horizon)])[0] for p in panels for i in range(len(p.forcing))]
        flat = np.concatenate([y for y in shared if y.shape[1] == m.QUERY_HORIZON+1])
        lone = np.concatenate([y for y in separate if y.shape[1] == m.QUERY_HORIZON+1])
        self.assertEqual(flat.tobytes(), lone.tobytes())

    @unittest.skipUnless(NATIVE, 'native kernels unavailable')
    def test_thread_count_keeps_every_bit(self):
        panels = small_panels()
        one = Bank(SEED, 'tanh', NativeBackend(1)).acquire(panels)
        many = Bank(SEED, 'tanh', NativeBackend(5)).acquire(panels)
        for a, b in zip(one, many):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_lanes_before_first_input_are_exactly_blank(self):
        for backend in backends():
            y = Bank(SEED, 'softsign', backend).acquire(small_panels())[0]
            self.assertFalse(np.any(y[0]), 'blank forcing row must equal its paired blank')
            self.assertFalse(np.any(y[:, 0]))
            self.assertTrue(np.any(y[1]))

    @unittest.skipUnless(NATIVE, 'native kernels unavailable')
    def test_native_and_numpy_implementations_agree(self):
        for mode in m.MODES:
            for a, b in zip(Bank(SEED, mode, NATIVE).acquire(small_panels()), Bank(SEED, mode, NumpyBackend()).acquire(small_panels())):
                self.assertLess(float(np.max(np.abs(a-b))), 1e-12)


class Reader(unittest.TestCase):
    def test_pareto_against_brute_force(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            xy = rng.integers(0, 6, (rng.integers(1, 40), 2)).astype(float)
            expected = [i for i, p in enumerate(xy) if not np.any(np.all(xy <= p, axis=1) & np.any(xy < p, axis=1))]
            self.assertEqual(pareto_indices(xy).tolist(), expected)

    def test_interval_filter_never_drops_a_frontier_point(self):
        rng = np.random.default_rng(11)
        for _ in range(200):
            n = rng.integers(2, 60)
            c0, c1 = rng.normal(size=(2, n))
            mask = certified_survivors(c0, np.full(n, .05), c1, np.full(n, .05))
            self.assertTrue(mask[pareto_indices(np.column_stack((c0, c1)))].all())

    @unittest.skipUnless(NATIVE, 'native kernels unavailable')
    def test_native_residual_matches_numpy_sum_bits(self):
        rng = np.random.default_rng(1)
        for dims in (1, 7, 8, 9, 127, 128, 129, 255, 1000, 3264):
            x, atoms = rng.normal(size=(2, dims)), rng.normal(size=(5, dims))
            ids = np.array([(0, 0), (1, 2), (4, 3)], dtype=np.int64)
            self.assertEqual(NATIVE.direct_costs(x, atoms, ids).tobytes(), direct_costs(x, atoms, ids).tobytes(), dims)

    def test_candidate_subset_keeps_cost_bits(self):
        rng = np.random.default_rng(2)
        x, atoms = rng.normal(size=(1, 3264)), structured_atoms(rng)
        selected = np.array([0, 3, 40, 500, 832])
        self.assertEqual(direct_costs(x, atoms, CANDIDATES)[0, selected].tobytes(), direct_costs(x, atoms, CANDIDATES[selected])[0].tobytes())

    def assert_same(self, a0, a1, x0, x1):
        for backend in backends():
            found = FakeTemplates(a0, a1, backend).frontiers(x0, x1)
            for q, frontier in enumerate(found):
                self.assertTrue(np.array_equal(frontier, full_frontier(x0, x1, a0, a1, q)), f'{backend.name} query {q}')

    def test_noisy_mixtures(self):
        rng = np.random.default_rng(8)
        a0, a1 = structured_atoms(rng), structured_atoms(rng)
        chosen = rng.integers(0, 833, 12)
        l, r = CANDIDATES[chosen].T
        self.assert_same(a0, a1, a0[l]+a0[r]+rng.normal(0., .02, (12, 3264)), a1[l]+a1[r]+rng.normal(0., .02, (12, 3264)))

    def test_exact_mixtures_ties_and_blank(self):
        rng = np.random.default_rng(9)
        a0, a1 = structured_atoms(rng), structured_atoms(rng)
        a0[5], a1[5] = a0[6], a1[6]
        chosen = rng.integers(0, 833, 6)
        l, r = CANDIDATES[chosen].T
        self.assert_same(a0, a1, a0[l]+a0[r], a1[l]+a1[r])
        self.assert_same(a0, a1, np.zeros((2, 3264)), np.zeros((2, 3264)))

    def test_near_ties_inside_the_rounding_bound(self):
        rng = np.random.default_rng(10)
        a0, a1 = structured_atoms(rng), structured_atoms(rng)
        a0[7] = a0[8]*(1+4*np.finfo(float).eps)
        a1[7] = a1[8]*(1-4*np.finfo(float).eps)
        self.assert_same(a0, a1, (a0[8]+rng.normal(0., 1e-9, 3264))[None], (a1[8]+rng.normal(0., 1e-9, 3264))[None])

    def test_tradeoff_frontier_with_many_points(self):
        rng = np.random.default_rng(12)
        a0, a1 = structured_atoms(rng), structured_atoms(rng)
        # Opposite targets in the two channels force several nondominated candidates.
        x0 = a0[3]+a0[40]+rng.normal(0., .3, 3264)
        x1 = a1[60]+a1[20]+rng.normal(0., .3, 3264)
        self.assert_same(a0, a1, x0[None], x1[None])


class Tokens(unittest.TestCase):
    def test_token_is_canonical_and_bounded(self):
        raw = encode([0, 1], graph_id='g', source_hash='s', reference_hash='r', observation_hash='o')
        token = json.loads(raw)
        self.assertEqual(canonical(token), raw)
        self.assertLessEqual(len(raw), 8192)
        self.assertEqual(token['status'], 'ambiguous')

    def test_packet_status(self):
        self.assertEqual(property_packet([0])['status'], 'unique')
        with self.assertRaises(ValueError):
            property_packet([833])
        with self.assertRaises(ValueError):
            property_packet([])


class FullRequest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = NATIVE or NumpyBackend()
        cls.result = run_request(BLOCK, 'softsign', cls.backend, source_hash=FIXTURE, keep_arrays=True)

    def test_counts(self):
        for producer in self.result['producers'].values():
            self.assertEqual(producer['observed'].shape, (386, 17, 384))
            self.assertEqual(producer['refs96'].shape, (96, 18, 384))
            self.assertEqual((len(producer['tokens16']), len(producer['tokens96'])), (386, 386))

    def test_certified_read_equals_full_residual(self):
        producer = self.result['producers']['A']
        templates = templates_from_references(producer['refs96'], 96)
        t0, t1 = channel_variables(templates)
        x0, x1 = channel_variables(producer['observed'])
        for q in range(0, 386, 37):
            self.assertTrue(np.array_equal(producer['frontiers96'][q], full_frontier(x0, x1, t0, t1, q)), q)

    def test_most_answers_are_unique_and_visits_drop(self):
        producer = self.result['producers']['B']
        stats = producer['read_stats'][16]
        self.assertGreater(stats['coordinates_direct']/stats['coordinates_visited'], 50)

    def test_repeat_is_identical(self):
        again = run_request(BLOCK, 'softsign', self.backend, source_hash=FIXTURE)
        self.assertEqual(tokens_digest(self.result), tokens_digest(again))


if __name__ == '__main__':
    unittest.main()
