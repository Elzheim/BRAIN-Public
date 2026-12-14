"""Bounded, token-only context queries over independent known-reset windows.

Answers quantify over empirical joint alternatives, not certified possible worlds.
A family name is not persistent object identity. Window order is supplied by the
assembler; this module does not infer physical chronology or learn a task head.
"""
import itertools
import json
from math import prod
from brain.tlr_binding import grammar, property_packet
from brain.tlr_serialization import canonical
from brain.tlr_use_contract import (PROFILE, CalibrationEpoch, ContractViolation,
    BoundedEvidenceConsumer, validate_token)
import numpy as np

QUESTIONS=('u_address_stable','u_last_equals_v_first','order_stable',
           'u_first_then_v_first','address_chain')
STATE_CAP=4096
NA='not_applicable'


def predicate(joints, question):
    if question not in QUESTIONS:raise ContractViolation('Unknown context question')
    if any(u<0 or v<0 for u,v,o in joints):return NA
    if question=='u_address_stable':return len({j[0] for j in joints})==1
    if question=='u_last_equals_v_first':return joints[-1][0]==joints[0][1]
    if question=='order_stable':return len({j[2] for j in joints})==1
    if question=='u_first_then_v_first':return joints[0][2]==0 and joints[-1][2]==2
    return all(a[1]==b[0] for a,b in zip(joints,joints[1:]))


def answer(joint_sets, question, *, cap=STATE_CAP):
    if question not in QUESTIONS:raise ContractViolation('Unknown context question')
    if type(cap) is not int or not 1<=cap<=STATE_CAP:raise ContractViolation('Bounded exact-enumeration budget required')
    if not 2<=len(joint_sets)<=4:raise ContractViolation('Context must contain2..4 windows')
    if any(not v for v in joint_sets):return dict(status='conflict',value=None,values=[],reason='empty_empirical_frontier')
    count=prod(map(len,joint_sets))
    if count>cap:
        # Sound superset relative to the candidate semantics; no truncated certainty.
        return dict(status='ambiguous',value=None,values=[False,True,NA],reason='state_budget_exhausted')
    values={predicate(v,question) for v in itertools.product(*joint_sets)}
    values=sorted(values,key=lambda v:(2 if v==NA else int(v)))
    return dict(status='unique' if len(values)==1 else 'ambiguous',
        value=values[0] if len(values)==1 else None,values=values,reason='empirical_joint_consensus')


class ContextIndex:
    """Read a bounded consumer snapshot without modifying its source evidence."""
    def __init__(self, consumer):
        if not isinstance(consumer,BoundedEvidenceConsumer):raise ContractViolation('Checked evidence consumer required')
        self.epoch=consumer.epoch;self.records={};self.labels={};stream=None
        for raw in consumer.snapshot():
            envelope=json.loads(raw)
            if (canonical(envelope)!=raw or set(envelope)!={'profile','epoch_id','stream_id','occurrence_id','use','token'}
                or envelope['profile']!=PROFILE or envelope['epoch_id']!=self.epoch.identity
                or envelope['use']!='reversible_evidence_only'):
                raise ContractViolation('Context envelope mismatch')
            if stream is not None and stream!=envelope['stream_id']:raise ContractViolation('Mixed streams')
            stream=envelope['stream_id'];key=envelope['occurrence_id']
            if key in self.records:raise ContractViolation('Duplicate occurrence')
            row,_=validate_token(canonical(envelope['token']),self.epoch,envelope['token']['observation_hash'])
            self.records[key]=raw
            self.labels[key]=tuple(tuple(x) for x in row['properties']['joint']['values'])
        self.stream_id=stream
        self.source_snapshot=consumer.snapshot()

    def query(self, occurrences, question, *, erased=None):
        if len(set(occurrences))!=len(occurrences):raise ContractViolation('Distinct occurrences required')
        if any(k not in self.labels for k in occurrences):raise ContractViolation('Unknown occurrence')
        if erased not in (None,'address','order'):raise ContractViolation('Unsupported relation-deletion control')
        sets=[self.labels[k] for k in occurrences]
        if erased:
            universe=tuple(sorted(set(map(tuple,grammar()[2].tolist()))))
            projected=[]
            for labels in sets:
                if erased=='address':
                    projected.append(tuple(j for j in universe if any(
                        (j[0]>=0,j[1]>=0,j[2])==(v[0]>=0,v[1]>=0,v[2]) for v in labels)))
                else:projected.append(tuple(j for j in universe if any(j[:2]==v[:2] for v in labels)))
            sets=projected
        return answer(sets,question)
