import gc
import itertools
import json
import unittest
import weakref
import numpy as np
from brain.tlr_candidate_context import answer, CandidateContext, QUESTIONS, LABELS, LANGUAGE
from brain.tlr_context_reuse import answer as legacy_answer, predicate, QUESTIONS as LEGACY, NA
from brain.tlr_federated_context import ProducerRegistry, SemanticContract, WitnessKey
from brain.tlr_use_contract import CalibrationEpoch, ContractViolation
from brain.tlr_binding import grammar, property_packet, encode


def oracle(joints, question):
    """Separate direct whole-context definition, not the state transition code."""
    if question in LEGACY:
        return predicate(joints, question)
    if question == 'u_present_every_window':
        return all(j[0] >= 0 for j in joints)
    if question == 'v_present_every_window':
        return all(j[1] >= 0 for j in joints)
    addresses = [{a for a in j[:2] if a >= 0} for j in joints]
    return all(a == addresses[0] for a in addresses)


class CandidateContextTests(unittest.TestCase):
    def registry(self, sets):
        contract = SemanticContract()
        r = ProducerRegistry(contract, 's')
        r.register('A', CalibrationEpoch('g', '1'*64, '2'*64, '3'*64, 'softsign'), contract)
        keys = []
        labels = grammar()[2]
        for i, values in enumerate(sets):
            ids = [int(np.flatnonzero(np.all(labels == v, axis=1))[0]) for v in values]
            raw = encode(property_packet(np.asarray(ids, dtype=int)), graph_id='g',
                source_hash='2'*64, reference_hash='3'*64, observation_hash='4'*64)
            w = str(i)
            r.declare_window(w, '5'*64)
            k = WitnessKey(w, 'A')
            r.accept(k, raw, input_hash='5'*64, observation_hash='4'*64)
            keys.append(k)
        return r, keys

    def test_content_hold_preserves_useful_address_without_claiming_content(self):
        sets = [[(0,-1,-1),(-1,0,-1)]] * 3
        self.assertEqual(answer(sets, 'occupied_address_set_stable')['value'], True)
        for q in ('u_present_every_window','v_present_every_window'):
            self.assertEqual(answer(sets,q)['values'], [False,True])
        self.assertEqual(answer(sets,'order_stable')['value'], NA)

    def test_all_singleton_pairs_match_independent_oracle(self):
        for a,b in itertools.product(sorted(LABELS), repeat=2):
            for q in QUESTIONS:
                r = answer([[a],[b]], q)
                self.assertEqual(r['values'], [oracle([a,b],q)])

    def test_joint_middle_dependence_is_not_cartesianized(self):
        sets = [[(3,0,0)],[(0,1,0),(1,2,2)],[(2,3,1)]]
        self.assertEqual(answer(sets,'address_chain')['values'],[False])
        # A marginal product would invent (0,2), incorrectly enabling True.

    def test_random_frontiers_match_exact_world_enumeration(self):
        labels = sorted(LABELS)
        rng = np.random.default_rng(2026102760)
        for _ in range(120):
            sets = [[labels[int(i)] for i in rng.choice(45,int(rng.integers(1,6)),replace=False)]
                    for _ in range(int(rng.integers(2,5)))]
            for q in QUESTIONS:
                expected = {oracle(v,q) for v in itertools.product(*sets)}
                self.assertEqual(set(answer(sets,q)['values']),expected)
                if q in LEGACY:
                    self.assertEqual(answer(sets,q),legacy_answer(sets,q))

    def test_operation_cap_is_conservative_and_full_universe_is_bounded(self):
        sets = [sorted(LABELS)]*4
        for q in QUESTIONS:
            self.assertEqual(answer(sets,q)['reason'],'empirical_joint_consensus')
            low = answer(sets,q,cap=1)
            self.assertEqual(low['reason'],'operation_budget_exhausted')
            self.assertTrue(set(answer(sets,q)['values']).issubset(low['values']))
        # Product45^4 is not enumerated or pruned by the finite-state evaluator.
        self.assertEqual(answer([[(-1,-1,-1)]]*4,'occupied_address_set_stable')['value'],True)

    def test_conflict_absence_and_unknown_are_different(self):
        self.assertEqual(answer([[],[(0,-1,-1)]],QUESTIONS[0])['status'],'conflict')
        self.assertEqual(answer([[(-1,-1,-1)]]*2,'u_present_every_window')['value'],False)
        bad = [([[(0,0,0)]]*2,QUESTIONS[0],8192),
               ([[(True,-1,-1)]]*2,QUESTIONS[0],8192),
               ([[(0.,-1,-1)]]*2,QUESTIONS[0],8192),
               ([[(0,-1,-1)]]*1,QUESTIONS[0],8192),
               ([[(0,-1,-1)]]*2,'unknown',8192),
               ([[(0,-1,-1)]]*2,QUESTIONS[0],True)]
        for s,q,c in bad:
            with self.assertRaises(ContractViolation): answer(s,q,cap=c)

    def test_checked_registry_provenance_rejection_and_source_immutability(self):
        r,keys = self.registry([[(0,-1,-1),(-1,0,-1)],[(0,-1,-1)]])
        before = (r.snapshot(),r.retained_bytes,r.metadata())
        c = CandidateContext(r)
        receipt = json.loads(c.receipt(keys,'occupied_address_set_stable'))
        self.assertEqual(receipt['schema'],LANGUAGE)
        self.assertEqual(receipt['answer']['value'],True)
        self.assertFalse(receipt['source_candidates_modified'])
        self.assertEqual(before,(r.snapshot(),r.retained_bytes,r.metadata()))
        for kk in ([keys[0],keys[0]],[keys[0],WitnessKey('unknown','A')]):
            with self.assertRaises(ContractViolation): c.query(kk,QUESTIONS[0])
        r.invalidate('A')
        with self.assertRaises(ContractViolation): c.query(keys,QUESTIONS[0])

    def test_no_global_retention(self):
        refs = []
        for _ in range(30):
            r,keys = self.registry([[(0,-1,-1)],[(0,-1,-1)]])
            c = CandidateContext(r)
            c.query(keys,'occupied_address_set_stable')
            refs.extend([weakref.ref(c),weakref.ref(r)])
            del c,r
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))


if __name__ == '__main__': unittest.main()
