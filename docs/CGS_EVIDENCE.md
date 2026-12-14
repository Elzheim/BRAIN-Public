# CGS evidence and limitations

Historical results (2026-10-30, registered E6–E8 confirmation). This is a scoped summary, not a copy of internal research manuscripts or a fresh reproduction.

| Profile | Complete independent graph pairs | Held pairs | Any wrong pair | Any truth-excluded pair |
|---|---:|---:|---:|---:|
| fixed16 | 4066/4096 | 30 | 0 | 0 |
| adaptive16→96 | 4086/4096 | 10 | 0 | 0 |
| fixed96 | 4089/4096 | 7 | 0 | 0 |

Pair completeness requires the registered observations and relations for both graphs and both modes to pass. The independent unit is the graph pair; individual episodes, queries and modes are not independent sample counts.

A2 adaptive supplementation is **not accepted for unconditional use**. In block 2242 (tanh), 24 relation responses and three primitive observations lost correct-unique status while the correct candidate remained in the candidate set. This is a single affected pair, not 27 independent failures. The additional reference calculation changes the template and can introduce Pareto tradeoffs. The adverse case remains a required regression and investigation target. No zero-risk, equivalence or arbitrary-input guarantee follows.

The prior study recorded local candidate replay for 8192 mode jobs, summary/registration checks and one independently replayed raw job. The entire raw data set was not independently replayed externally. The public candidate is not a full reproduction package of those original experiments.

The fixed16 and fixed96 CPU demonstration acquires full96 and selects a 16-reference subset; it is not a measurement of actual16 acquisition savings. The reference-budget API can also accept an actual16 array supplied by the caller. Supplementation is experimental and not invoked by the example.

한국어: 고정 참조는 제한된 연구용 프로파일이다. 자동 보충은 평균 완전성을 개선했지만 기존 확정 손실 기준을 통과하지 못했다. 실패와 보류, 원자료 독립 검증의 범위를 보존한다.
