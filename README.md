# BRAIN — Bio-inspired Relation Analysis Network

### From sensory signals to relational evidence

**A training-free dynamical front end for exploring how sensory information becomes structured, inspectable evidence.**

[English](#the-research-question) · [한국어](#한국어-연구-소개) · [Research scope](#release-scope) · [Evidence](#evidence-and-open-problems)

> **Initial research edition — 0.1.0.** A source-only CPU research tool, not a finished cognitive system. See the [license and attribution](#contribute-and-cite), [usage contract](docs/USAGE.md) and [CI checks](https://github.com/Elzheim/BRAIN-Public/actions).

## The research question

Can a computational system preserve the address, temporal order and relationships of sensory events **before** learned recognition or downstream inference? BRAIN investigates this question through graph dynamics and a bounded relation reader, without pretrained object recognition or a task-trained classifier in the demonstrated path.

The immediate goal is not to reproduce a human brain or build AGI. It is to develop a reusable, inspectable substrate for relation-aware sensory processing. Rather than always forcing a single answer, the reader retains competing candidates and can explicitly abstain.

## How the research edition works

```mermaid
flowchart LR
    A["Addressed sensory events"] --> B["Fixed-mask dynamical engine"]
    B --> C["Functional Cell observations"]
    C --> D["TLR: forward relation readout"]
    D --> E["Relation evidence tokens"]
    E --> F["Independent evaluation / CGS"]
    E -. "future research, not in this edition" .-> G["Memory, learning and cognition"]
```

The research edition provides a standalone forward path. Detailed foundational design manuscripts and non-released algorithms are outside its scope.

## Release scope

| Component | Research edition |
|---|---|
| CPU fixed-mask graph execution and observation acquisition | Included |
| Forward TLR Functional Cell / fixed177 relation grammar | Included |
| Reference calibration, channel residuals, Pareto candidate selection | Included |
| Explicit uncertainty, provenance and evidence tokens | Included |
| CGS fixed-reference interfaces and reliability evidence | Included |
| Adaptive reference supplementation | Experimental; explicit opt-in only |
| Foundational theory manuscripts, internal research history | Not included |
| Dynamic route creation/removal research, inverse TLR, YZ, SS, memory and higher cognition | Not included |

The demonstrated physical panel is limited to two temporal carrier families, four addresses, known reset and paired blank observations. The 833-candidate grammar is not evidence that every possible input has been validated.

## Evidence and open problems

The following numbers are historical research results, not a new independent reproduction of this edition.

| Study | Result | Boundary |
|---|---|---|
| fixed177 independent confirmation | 128 graphs; 90,624 queries; no recorded wrong or held result | Finite registered panel |
| CGS fixed16 | 4,066 / 4,096 complete graph pairs | Limited calibrated domain |
| CGS fixed96 | 4,089 / 4,096 complete graph pairs | Limited calibrated domain |
| CGS adaptive16→96 | 4,086 / 4,096 complete graph pairs | Not accepted for unconditional use |

More references do not necessarily improve every individual decision. An adaptive supplementation counterexample lost previously unique correct decisions without excluding the correct candidate. This is an open reliability problem, not a success to hide.

See [CGS evidence and limitations](docs/CGS_EVIDENCE.md). Regression results for this candidate are recorded separately. No real-world generalization, biological fidelity, production safety or superiority over learned models is claimed.

## Where the research is going

| Horizon | Goal |
|---|---|
| **Now — relation evidence** | Reproducible addressed acquisition and bounded forward readout |
| **Next — reliability and broader inputs** | Evaluate cross-graph consistency, uncertainty, richer temporal inputs and independent baselines |
| **Long-term — experience and cognition** | Investigate how relation evidence can support memory, learning, multimodal experience and adaptive behavior |

The long-term items are research goals rather than features of this edition. BRAIN is not a claim of artificial general intelligence.

## Quick start

Linux, Python 3.12, NumPy and a C++17 compiler (g++ or clang++).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.forward_readout
```

The example acquires references and a registered query panel with the native CPU backend. It reports evidence tokens rather than reconstructing inputs. The NumPy backend is available for reference use. Use trusted inputs; this research code has not undergone comprehensive adversarial native-boundary testing. GPU and continuous cognitive execution are outside this initial candidate.

## Contribute and cite

Independent reproduction, numerical checks, counterexamples, improved input-boundary checks and review of the uncertainty contract are especially welcome. See [CONTRIBUTING](CONTRIBUTING.md).

Original research credit: **Elzheim**. Original software: [BSD-3-Clause](LICENSE). Original documentation: [CC BY 4.0](LICENSE-DOCS). See [NOTICE](NOTICE), [third-party notices](THIRD_PARTY_NOTICES.md), [research provenance](RESEARCH_PROVENANCE.md) and [citation metadata](CITATION.cff). Preserve attribution and applicable notices when redistributing. Scholarly citation is requested separately, not an additional software license condition.

---

## 한국어 연구 소개

### 감각으로부터 관계 증거까지

BRAIN은 사전학습된 객체 인식이나 과제별 학습 분류기에 의존하기 이전에, 감각 입력의 **주소와 시간적 선후 및 관계**를 보존하고 판독할 수 있는 계산 구조를 연구한다. 인간의 뇌를 재현하거나 AGI를 완성하는 프로젝트가 아니라, 감각 처리와 후속 인지 사이의 기초 계산 계층을 구축하려는 연구다.

이 연구판은 고정 구조 CPU 엔진, Functional Cell의 관측 취득, TLR의 정방향 판독, 후보 집합과 보류를 보존하는 증거 토큰, CGS 신뢰성 검증 결과를 제공한다. 기초 동역학 및 가소성의 상세 설계 문서와 역상·기억·학습·상위 인지 모델의 구현은 포함하지 않는다.

**현재 위치:** 제한된 합성 입력 영역에서 관계 판독을 검증하고 있다. CGS에서 참조를 늘렸음에도 기존 정답 확정이 보류로 바뀐 사례가 있어, 해당 결과를 숨기지 않고 개선 대상으로 남긴다.

**목표 지점:** 관계 판독의 외부 재현과 신뢰성 개선을 거쳐 더 복잡한 감각 입력으로 확대하고, 장기적으로 관계 증거를 기억·학습·다감각 경험 및 행동에 연결할 수 있는지 탐구한다. 후속 목표가 달성되었다는 의미는 아니다.

연구 설계 및 기여: **Elzheim**. 원본 소스는 BSD-3-Clause, 연구 문서는 CC BY 4.0을 따른다. 재배포 시 적용되는 출처 및 저작권 고지를 보존하고 학술 연구에서 활용할 때는 CITATION.cff를 참고하여 인용해 주기 바란다.
