"""Input reachability: every external address needs a retained edge into its input nodes. NumPy only."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_grid import model as m
from brain_grid.numpy_backend import NumpyBackend
from brain_grid.pipeline import Bank, Session
from brain_grid.reader import reference_peaks

# Block 3 of the implementation comparison: the legacy mask removes all 16 potential input edges of address 2.
CUT_OFF_SEED = 1902054842
# Block 314: one of the two input nodes of address 0 keeps no edge, the other keeps three. Still reachable.
HALF_SEED = 2834770058
# Block 472: channel 1 cancels at address 3 in the rewired control only.
REWIRED_SILENT_SEED = 2901002463
GOOD_SEEDS = tuple(m.DEFAULT_BLOCK['graphs'])+(64001,)


class MaskRules(unittest.TestCase):
    def test_legacy_mask_is_the_frozen_recipe(self):
        for seed in GOOD_SEEDS+(CUT_OFF_SEED,):
            base = m.potential_graph(seed)
            mask, draws = m.edge_mask(base, seed, 'legacy')
            frozen = np.random.default_rng(seed+m.MASK_SEED_OFFSET).random(base.edges) < m.MASK_PROBABILITY
            self.assertEqual(draws, 1)
            self.assertEqual(mask.tobytes(), frozen.tobytes())

    def test_known_seed_loses_one_address(self):
        base = m.potential_graph(CUT_OFF_SEED)
        mask, _ = m.edge_mask(base, CUT_OFF_SEED)
        counts = m.input_edge_counts(base, mask)
        self.assertEqual(counts.shape, (4, 2))
        self.assertEqual(counts[2].tolist(), [0, 0])
        self.assertEqual(m.cut_off_addresses(base, mask), (2,))
        self.assertEqual(int(m.input_edge_counts(base, np.ones(base.edges, dtype=bool))[2].sum()), 16)

    def test_guarded_mask_redraws_only_what_it_must(self):
        base = m.potential_graph(CUT_OFF_SEED)
        legacy, _ = m.edge_mask(base, CUT_OFF_SEED)
        guarded, draws = m.edge_mask(base, CUT_OFF_SEED, 'guarded')
        self.assertEqual(draws, 2)
        self.assertEqual(m.cut_off_addresses(base, guarded), ())
        self.assertNotEqual(guarded.tobytes(), legacy.tobytes())
        self.assertEqual(guarded.tobytes(), m.edge_mask(base, CUT_OFF_SEED, 'guarded')[0].tobytes())
        for seed in GOOD_SEEDS+(HALF_SEED,):
            base = m.potential_graph(seed)
            guarded, draws = m.edge_mask(base, seed, 'guarded')
            self.assertEqual(draws, 1)
            self.assertEqual(guarded.tobytes(), m.edge_mask(base, seed)[0].tobytes())

    def test_half_connected_address_counts_as_reachable(self):
        base = m.potential_graph(HALF_SEED)
        mask, _ = m.edge_mask(base, HALF_SEED)
        self.assertEqual(m.input_edge_counts(base, mask)[0].tolist(), [3, 0])
        self.assertEqual(m.cut_off_addresses(base, mask), ())

    def test_rewired_control_keeps_the_counts(self):
        for seed, rule in ((CUT_OFF_SEED, 'legacy'), (CUT_OFF_SEED, 'guarded'), (GOOD_SEEDS[0], 'legacy')):
            base = m.potential_graph(seed)
            mask, _ = m.edge_mask(base, seed, rule)
            graph, same = m.within_role_graph(seed, rule)
            self.assertEqual(np.asarray(same).tobytes(), mask.tobytes())
            self.assertEqual(m.input_edge_counts(graph, same).tolist(), m.input_edge_counts(base, mask).tolist())
        self.assertEqual(m.cut_off_addresses(*m.within_role_graph(CUT_OFF_SEED, 'guarded')), ())

    def test_silent_channels(self):
        """Channel 1 is g0*f0 - g1*f1 at an input node; it can cancel exactly although the address is well connected."""
        base = m.potential_graph(HALF_SEED)
        mask, _ = m.edge_mask(base, HALF_SEED)
        self.assertEqual(m.input_edge_counts(base, mask)[3].tolist(), [8, 7])
        factors = m.input_channel_factors(base, mask)
        self.assertEqual([row[1] for row in factors[3]], [0, 0])
        self.assertEqual([row[2] for row in factors[3]], [Fraction(2, 75), Fraction(-2, 35)])
        self.assertEqual(m.silent_channels(base, mask), ((3, 1),))
        self.assertEqual(m.silent_channels(*m.within_role_graph(HALF_SEED)), ((3, 1),))
        # Block 472: the rewiring moves edges between ports, so only the rewired control is silent.
        base = m.potential_graph(REWIRED_SILENT_SEED)
        self.assertEqual(m.silent_channels(base, m.edge_mask(base, REWIRED_SILENT_SEED)[0]), ())
        self.assertEqual(m.silent_channels(*m.within_role_graph(REWIRED_SILENT_SEED)), ((3, 1),))
        # A cut-off address is not called silent, and a clean seed has neither problem.
        base = m.potential_graph(CUT_OFF_SEED)
        self.assertEqual(m.silent_channels(base, m.edge_mask(base, CUT_OFF_SEED)[0]), ())
        with self.assertRaises(ValueError):
            m.silent_channels(base, np.ones(3, dtype=bool))

    def test_unknown_rule_is_refused(self):
        with self.assertRaises(ValueError):
            m.edge_mask(m.potential_graph(GOOD_SEEDS[0]), GOOD_SEEDS[0], 'repair')
        with self.assertRaises(ValueError):
            m.input_edge_counts(m.potential_graph(GOOD_SEEDS[0]), np.ones(3, dtype=bool))


class Policies(unittest.TestCase):
    def test_operators_follow_the_policy(self):
        graph, mask = m.within_role_graph(CUT_OFF_SEED)
        with self.assertRaises(ValueError):
            m.Operators(graph, mask, 'softsign', 'error')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            op = m.Operators(graph, mask, 'softsign')
        self.assertTrue(any(issubclass(w.category, m.InputReachabilityWarning) for w in caught))
        self.assertEqual(op.cut_off, (2,))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertEqual(m.Operators(graph, mask, 'softsign', 'ignore').cut_off, (2,))
            self.assertEqual(m.Operators(*m.within_role_graph(CUT_OFF_SEED, 'guarded'), 'softsign').cut_off, ())
            self.assertEqual(m.Operators(*m.within_role_graph(GOOD_SEEDS[0]), 'tanh').cut_off, ())
        with self.assertRaises(ValueError):
            m.Operators(graph, mask, 'softsign', 'maybe')

    def test_session_refuses_before_it_acquires_anything(self):
        block = dict(m.DEFAULT_BLOCK, graphs=[CUT_OFF_SEED, GOOD_SEEDS[0]])
        session = Session(block, 'softsign', NumpyBackend(), source_hash='f'*64, mask_rule='legacy', inputs='error')
        with self.assertRaises(ValueError):
            session.warm_up(prepare=False)
        with self.assertRaises(ValueError):
            Session(block, 'softsign', NumpyBackend(), source_hash='f'*64, mask_rule='repair')


class Calibration(unittest.TestCase):
    def test_cut_off_address_gives_exactly_zero_response(self):
        """The reason for the rule: an event at a cut-off address leaves the source untouched, bit for bit."""
        specs = m.reference_specs()
        indices = tuple(i for i, s in enumerate(specs) if s[4] == 0 and s[2] == 1 and s[3] == 1.)   # 8 episodes: 2 contents x 4 addresses
        panels = m.reference_panels(indices, 4181006904, 'references')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', m.InputReachabilityWarning)
            y = Bank(CUT_OFF_SEED, 'softsign', NumpyBackend(), mask_rule='legacy', inputs='warn').acquire(panels)[0]
        peaks = np.zeros(4)
        for i, row in zip(indices, y):
            peaks[specs[i][1]] = max(peaks[specs[i][1]], float(np.abs(row).max()))
        self.assertEqual(peaks[2], 0.)
        self.assertTrue(np.all(peaks[[0, 1, 3]] > 1e-3))
        mended = Bank(CUT_OFF_SEED, 'softsign', NumpyBackend(), mask_rule='guarded').acquire(panels)[0]
        self.assertTrue(all(float(np.abs(row).max()) > 1e-3 for row in mended))

    def test_silent_channel_reaches_the_receiver_only_through_the_coupling(self):
        """Address 3 of the block-314 graph: channel 1 cancels at both input nodes, channel 2 does not."""
        specs = m.reference_specs()
        indices = tuple(i for i, s in enumerate(specs) if s[4] == 0 and s[2] == 1 and s[3] == 1.)
        y = Bank(HALF_SEED, 'softsign', NumpyBackend()).acquire(m.reference_panels(indices, 965546520, 'references'))[0]
        energy = np.zeros((4, 2))
        for i, row in zip(indices, y):
            energy[specs[i][1]] += np.sum(np.asarray(row).reshape(-1, 3, 2, 64)**2, axis=(0, 1, 3))
        self.assertLess(energy[3, 0], 1e-3*energy[[0, 1, 2], 0].min())
        self.assertGreater(energy[3, 1], 1e-3*energy[[0, 1, 2], 1].min())

    def test_reference_peaks(self):
        refs = np.zeros((96, 18, 384))
        specs = m.reference_specs()
        for i, s in enumerate(specs):
            if s[1] != 1:
                refs[i, 5, 7] = -(1+s[1])
        self.assertEqual(reference_peaks(refs).tolist(), [1., 0., 3., 4.])
        with self.assertRaises(ValueError):
            reference_peaks(refs[:5])


if __name__ == '__main__':
    unittest.main()
