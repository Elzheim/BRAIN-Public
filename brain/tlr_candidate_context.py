"""Exact, bounded questions over empirical JOINT alternatives, without learning.

The five v1 predicates retain their mixed-input applicability. Three explicitly
named questions also apply to single/blank inputs. No source candidate is removed,
no witnesses of the same occurrence are fused, and no probability is inferred.
"""
import hashlib
from numbers import Integral
from brain.tlr_binding import grammar
from brain.tlr_serialization import canonical
from brain.tlr_context_reuse import QUESTIONS as LEGACY, NA
from brain.tlr_federated_context import FederatedContext, WitnessKey
from brain.tlr_use_contract import ContractViolation

LANGUAGE = 'tlr-candidate-context-v2'
QUESTIONS = LEGACY + ('u_present_every_window', 'v_present_every_window',
                       'occupied_address_set_stable')
OPERATION_CAP = 8192
LABELS = frozenset(map(tuple, grammar()[2].tolist()))


def _checked(sets, question, cap):
    if question not in QUESTIONS:
        raise ContractViolation('Unknown candidate-context question')
    if type(cap) is not int or not 1 <= cap <= OPERATION_CAP:
        raise ContractViolation('Operation budget outside candidate-context profile')
    if not isinstance(sets, (tuple, list)) or not 2 <= len(sets) <= 4:
        raise ContractViolation('Context must contain2..4 windows')
    result = []
    for values in sets:
        if not isinstance(values, (tuple, list)) or len(values) > len(LABELS):
            raise ContractViolation('Bounded joint alternatives required')
        checked = set()
        for j in values:
            if (not isinstance(j, (tuple, list)) or len(j) != 3 or
                any(isinstance(v, bool) or not isinstance(v, Integral) for v in j)):
                raise ContractViolation('Integer joint triple required')
            j = tuple(map(int, j))
            if j not in LABELS:
                raise ContractViolation('Joint triple outside fixed grammar')
            checked.add(j)
        result.append(tuple(sorted(checked)))
    return result


def _step(state, j, i, last, question):
    u, v, order = j
    if question in LEGACY:
        if state == NA or u < 0 or v < 0:
            return NA
        if question in ('u_address_stable', 'order_stable'):
            key = u if question == 'u_address_stable' else order
            return (key, True) if i == 0 else (state[0], state[1] and key == state[0])
        if question == 'u_last_equals_v_first':
            return v if i == 0 else (u == state if last else state)
        if question == 'u_first_then_v_first':
            return order == 0 if i == 0 else (state and order == 2 if last else state)
        return (v, True) if i == 0 else (v, state[1] and state[0] == u)
    if question in ('u_present_every_window', 'v_present_every_window'):
        present = (u if question[0] == 'u' else v) >= 0
        return present if i == 0 else state and present
    key = tuple(sorted({a for a in (u, v) if a >= 0}))
    return (key, True) if i == 0 else (state[0], state[1] and key == state[0])


def _finish(state, question):
    if state == NA:
        return NA
    if question in ('u_address_stable', 'order_stable', 'address_chain',
                    'occupied_address_set_stable'):
        return state[1]
    return state


def answer(sets, question, *, cap=OPERATION_CAP):
    """Finite-state variable elimination, exact relative to supplied frontiers.

States merge only identical future-relevant joint information. This removes the
Cartesian enumeration cap, not an empirical uncertainty. If a caller lowers the
operation budget, return a conservative answer superset; never truncate evidence.
"""
    sets = _checked(sets, question, cap)
    if any(not v for v in sets):
        return dict(status='conflict', value=None, values=[],
                    reason='empty_empirical_frontier')
    states = {None}
    operations = 0
    for i, labels in enumerate(sets):
        next_states = set()
        for state in states:
            for j in labels:
                operations += 1
                if operations > cap:
                    values = [False, True, NA] if question in LEGACY else [False, True]
                    return dict(status='ambiguous', value=None, values=values,
                                reason='operation_budget_exhausted')
                next_states.add(_step(state, j, i, i == len(sets)-1, question))
        states = next_states
    values = sorted({_finish(s, question) for s in states},
                    key=lambda v: 2 if v == NA else int(v))
    return dict(status='unique' if len(values) == 1 else 'ambiguous',
                value=values[0] if len(values) == 1 else None, values=values,
                reason='empirical_joint_consensus')


class CandidateContext(FederatedContext):
    """Use the existing checked physical registry with a separate query language.

The physical semantic contract remains v1. This class does not alter its query
language field or pretend the new questions were qualified by the earlier study.
Receipts explicitly identify the new consumer/query language and source hashes.
"""
    def query(self, witnesses, question, *, cap=OPERATION_CAP):
        if (not isinstance(witnesses, (tuple, list)) or not 2 <= len(witnesses) <= 4 or
            any(not isinstance(k, WitnessKey) for k in witnesses)):
            raise ContractViolation('2..4 typed witnesses required')
        if len({k.window for k in witnesses}) != len(witnesses):
            raise ContractViolation('One witness per distinct logical window required')
        return answer([self._registry.joint(k) for k in witnesses], question, cap=cap)

    def receipt(self, witnesses, question):
        result = self.query(witnesses, question)
        return canonical(dict(schema=LANGUAGE, physical_semantic_id=self._registry.contract.identity,
            question=question, answer=result, evidence_kind='empirical_joint_alternatives',
            source_candidates_modified=False, witnesses=[dict(window=k.window, producer=k.producer,
                envelope_sha256=hashlib.sha256(self._registry._records[k]).hexdigest()) for k in witnesses]))
