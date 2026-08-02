# 온톨로지 확장 — 작업 지침서 (self-contained)

> **이 문서의 목적.** 온톨로지/KG 를 별도(격리) 환경에서 진행할 때의 **방향·순서·첫 스텝·성공기준**을 한 장에 담는다. clone 환경에서 이 문서만 봐도 무엇을 왜 어떤 순서로 하는지 알 수 있게 자체 완결로 쓴다. 설계 배경은 [DESIGN.md](DESIGN.md)「온톨로지 확장」, 추출품질 실측은 [../CLAUDE.md](../CLAUDE.md) §10.1·§10.4·§10.16.

---

## 0. 한 줄 방향

**"엔티티는 잡는데 관계(엣지)를 못 만든다"는 실측된 격차를, 타입 온톨로지(도메인/레인지 제약)로 좁힌다.** 단 **경량(현 스택, 의존성 0)으로 먼저 값어치를 증명한 뒤**에만 형식 온톨로지(Neo4j+추론)의 무거운 인프라로 승격한다.

> ### 🟠 2026-08-02 추가 — Phase 2 를 **일부 지어봤고, 게이트 판단이 옳았다**
>
> 아래 §6 게이트가 실패했으므로 원래는 Phase 2 로 가지 않는 게 맞다. 사용자 판단으로
> **형식 온톨로지(OWL + subsumption 추론)** 를 실제로 만들어 재봤다.
>
> - **만든 것**: Wikidata `P1647(subproperty of)` → 96개 P-ID 의 관계 계층(63/96 이 상위 보유,
>   우리 96종 안 82쌍) + `rdfs:domain/range` → OWL/Turtle 직렬화 + owlrl RDFS 폐포.
>   **클래스 is-a 계층은 만들지 않았다** — DocRED gold 에 없어서 지어내면 §7 위반이고 채점 불가.
> - **채점에 추론 적용**: 라벨 recall 0.121→**0.135**(+12% 상대). 단 이건 **채점 완화**다 —
>   "예측이 gold 보다 더 구체적이었던 건"을 인정한 것이지 시스템이 좋아진 게 아니다.
> - **파이프라인에 추론 적용**(적합성 검증을 subsumption 으로): **엄격한 상위집합**으로 39개 엣지를
>   구제해 유의하지만(p=3.6e-12) **절대값 +0.005 로 미미**하고 **spurious 는 +0.012 악화**.
> - **→ 형식 온톨로지 추론은 작동한다. 값어치가 실무적으로 무시할 수준일 뿐이다.**
>   Neo4j·SHACL·엔티티 IRI 해소 같은 나머지 무거운 인프라로 갈 근거는 **여전히 없다.**
> - 상세: [DESIGN.md](DESIGN.md) §(10) · 산출물 `config/docred_ontology.ttl`·`docred_subprop.json`
>
> ### 🔴 실행 상태 (2026-08-01) — Phase 1 완료, **Phase 2 진행 안 함**
>
> 이 문서의 Phase 1(경량 온톨로지)을 실행했고 **판정 기준을 통과하지 못했다.** 무라벨 엣지 recall
> 에서 온톨로지의 순기여는 **0**(대조군 대비 p=0.78). 따라서 **Phase 2(Neo4j·owlready2)로 가지 않는다** —
> 이 문서 §6 의 지시대로다.
>
> 다만 온톨로지가 **이긴 축은 따로 있다**: 라벨 정확도 0.062→**0.120**(p=6e-54), 엔티티 recall
> 0.772→**0.894**(p=1e-100), 타입 적합성 위반 0.001. §8 의 원래 성공 기준에 이 축들이 없어서
> **기준 자체를 개정했다**(그대로 두면 "효과 없음"이라는 잘못된 결론이 난다).
>
> **가장 중요한 발견**: "온톨로지 효과"의 절반은 **2패스로 쪼개기만 해도** 나온다 — LLM 은 이미
> Wikidata 어휘를 알고 있다. T-Box 를 저작하기 전에 **프롬프트 구조부터 의심하라**.
>
> 아래 본문에는 각 스텝의 실행 결과가 인용구로 붙어 있다. 상세: [DESIGN.md](DESIGN.md)
> 「온톨로지 가설 검증」 · [LOG.md](LOG.md) 2026-08-01.

---

## 1. 왜 온톨로지인가 — 풀려는 문제

이 프로젝트의 출발 명제는 **문서 간 연결성**이다. 그래프 계열이 그걸 노렸지만, 실측에서 **자체 그래프 추출이 노드는 잡고 연결을 못 만드는** 결함이 드러났다:

**graphrag_e2b 추출품질 vs gold KG (Re-DocRED n=200, `scripts/eval_extraction.py`)**

| 지표 | 값 | 의미 |
| --- | --- | --- |
| 엔티티 recall | **0.769** | 노드는 잘 잡음 |
| 엣지 도달가능(양끝 엔티티 잡음) | **0.715** | gold 관계의 양 끝을 72% 확보 |
| 엣지 recall(실제 연결) | **0.240** | 그런데 실제 연결은 24%만 |

→ **도달가능(0.72) − 실제연결(0.24) = 약 48%p 의 gold 관계가 "두 엔티티를 다 잡고도 엣지가 없다".** 이게 온톨로지가 겨냥하는 정확한 격차다. **타입 스키마 + 도메인/레인지 제약**으로 "어떤 타입 사이에 어떤 관계가 성립하는가"를 명시하면, 추출기가 관계를 더 잘 만들 것이라는 게 핵심 가설.

---

## 2. 핵심 구분 — typed schema ≠ formal ontology

"온톨로지"는 수준이 갈린다. 배관(백엔드 어댑터)만으론 안 되고, **성격이 다른 선행 6종**이 있다:

| # | 선행 작업 | 현황 (2026-08-01 Phase 1 실행 후) | 형식 온톨로지에 필수? |
| --- | --- | --- | --- |
| 1 | **T-Box 정의** — 클래스 계층(is-a)·관계 도메인/레인지·카디널리티·공리 | **부분** — 도메인/레인지 ✅(`config/docred_tbox.json`, train split 유도) · **is-a 계층 ❌**(6클래스 평면) | ✅ |
| 2 | **적합성 검증 추출** — mention→클래스, 도메인/레인지 위반 거부 | **✅ 완료** — `graphrag_onto`, 위반율 0.001 | ✅ |
| 3 | **엔티티 해소 → canonical id (A-Box)** | **측정 후 기각** — 이 코퍼스엔 헤드룸 없음(보수적 병합 −0.007) | ✅ |
| 4 | **추론 가능 저장소** — RDF+OWL / Neo4j+SHACL | ❌ — **게이트 실패로 진행 안 함**(§6 Phase 1 판정) | ✅ (경량은 불필요) |
| 5 | **온톨로지 인지 검색** — 타입제약 순회·subsumption | **✅ 완료(08-02)** — `graphrag_onto_ir`. 발동 시 정밀도 **1.00**(22/22)이나 발동률 22%. 검색 recall 0.79→**0.85**(p=0.11), **judge 는 변화 없음**(p=0.55) | ← 어댑터 층은 여기만 |
| 6 | **온톨로지 품질 지표** — 관계경로 정답성·spurious율 | **✅ 완료** — `eval_extraction.py` 에 라벨·방향·적합성·spurious 추가 | ✅ |

> **★ 지금 만든 것은 엄밀히 "온톨로지"가 아니라 타입 제약이 붙은 추출기다.** 클래스 계층(1)도,
> 추론(4)도, 온톨로지 기반 검색(5)도 없다. 특히 **5가 빠진 것이 결정적** — 온톨로지의 절반은
> 검색에서 쓰이는데 그걸 안 했으므로, Phase 1 이 검증한 것은 "**온톨로지 제약 추출**이 연결성·
> 답변을 못 올린다"이지 "온톨로지가 무용하다"가 아니다. 트랙을 이어간다면 **다음은 5이지
> 1·4가 아니다**(순서 역전 금지).

- **경량(typed schema)** = 1·2 부분 + 정규화. 현 스택으로 **의존성 0**.
- **형식(formal)** = 1(계층·공리)·4(추론 저장소)·6 이 필수 → **무거운 인프라**(이 clone 환경의 이유).

---

## 3. T-Box 설계의 첫 결정 — 세 구조를 구분하라

온톨로지는 **관계 + 계층**인데, "계층"이 **두 종류**로 갈린다. 셋을 섞으면 추론이 깨진다(예: 부품이 BOM 을 "상속"한다고 오추론).

| 구조 | 온톨로지 용어 | 예 | 맞는 검색 |
| --- | --- | --- | --- |
| **is-a 분류** | taxonomy / subsumption (**T-Box 뼈대**) | 정규직→직원→사람 / 완제품→제품 | subsumption·계층요약 |
| **part-of 구성** | meronomy | 부서→사업부 / 부품→BOM / 빈→존→창고 | 롤업(전이) 요약 |
| **N:M 연관** | object property (domain/range) | 직원—소속→부서 / 로트—소비→작업지시 | 다중홉·PPR |

**is-a = T-Box 뼈대. part-of·N:M = 대부분 A-Box.** 「정의·분류가 중요」 = is-a taxonomy + 허용 관계(domain/range) 확정 = **왜 선행 1 이 병목인지**.

---

## 4. 환경 — 이 clone 이 "격리 환경"이다

형식 온톨로지의 추론 저장소는 **런타임/서비스 의존성**이라 본체 파이프라인(로컬 e5·Gemini·LlamaIndex, numpy 1.26 등)에 섞으면 과복잡·취약해진다. **그래서 별도 clone 에서 진행한다(=지금 여기).** 여기선 무거운 걸 깔아도 된다.

- **Neo4j**: `docker-compose.yml` 에 이미 정의됨(APOC + Graph Data Science = Louvain 커뮤니티·PageRank). `docker compose up -d neo4j` → http://localhost:7474 (neo4j/ragbench123). `.env` 에 `NEO4J_URL/USER/PASSWORD`.
- **형식 온톨로지 라이브러리**(형식 단계에서): `rdflib` + `owlready2`(HermiT/Pellet 추론기, **JVM 필요**) 또는 Neo4j + n10s(RDF)/SHACL.
- **경량 단계는 새 의존성 0** — 현 스택으로 바로.

---

## 5. 검증 데이터 — 문서(DocRED)부터

| 시스템 | 온톨로지/표준 | 데이터 | 우선 |
| --- | --- | --- | --- |
| **📄 문서** | W3C Org · PROV-O · RiC-O | **Re-DocRED**(gold 문서→엔티티+Wikidata관계) | **1 (지금)** |
| 🖥 관제 | Brick · SSN/SOSA · ISA-95 | Mortar(실건물+Brick+시계열) | 2 |
| 🤖 로봇 | IEEE 1872 CORA · KnowRob | ALFRED · VirtualHome · 3DSSG | 3 |

**DocRED 1순위 근거**: ① 이미 gold 문서-KG 를 준다(`scripts/build_docred_bench.py` → `config/docred_gold.json`) ② 추출이 정답 구조를 재현하나 직접 채점 가능(선행 2·6) ③ Wikidata 관계 스키마가 **T-Box 를 공짜로 공급**(선행 1 우회, `config/docred_rel_info.json` 91종).

---

## 6. 단계적 로드맵

```
Phase 0  baseline 재현 ─ graphrag_e2b 추출 → eval_extraction (엔티티 0.77 / 엣지 0.24 확인)
Phase 1  경량 온톨로지 ─ SchemaLLMPathExtractor(도메인/레인지) + 엔티티 정규화 → 엣지 recall 오르나?  [의존성 0]
Phase 2  형식 온톨로지 ─ Neo4j 적재 + owlready2 추론(subsumption·제약검사) + A-Box 엔티티해소   [무거운 인프라]
Phase 3  온톨로지 검색 ─ 타입제약 순회·subsumption 매칭 + 연결성 지표로 채점(관계경로·spurious)
```

**Phase 1 을 통과(엣지 recall 유의 개선)하지 못하면 Phase 2 로 가지 마라.** 무거운 인프라는 경량이 값어치를 증명한 뒤에만.

### ★ Phase 1 판정 결과 (2026-08-01) — **통과 실패 → Phase 2 진행 안 함**

| 지표 | e2b(baseline) | 2pass(대조군) | **onto** | onto+교정 |
| --- | --- | --- | --- | --- |
| 엔티티 recall | 0.770 | 0.772 | **0.894** | 0.894 |
| 엣지 recall(무라벨) — **이 문서의 판정 기준** | 0.241 | 0.252 | 0.251 | 0.275 |
| **엣지 recall(+방향+라벨)** — 기준에 없던 축 | 0.003 | 0.062 | **0.120** | **0.129** |

- **판정 기준(무라벨 엣지 recall)으로는 실패다.** onto 0.251 은 대조군 0.252 와 **구별되지 않는다**
  (McNemar p=0.78). 즉 **온톨로지의 연결성 축 순기여는 0**이다. → Phase 2(Neo4j·owlready2) 진행 안 함.
- **⚠️ 다만 이 기준만 보면 잘못된 결론이 난다** — §8 참고. 온톨로지가 실제로 이긴 축은 **라벨**
  (0.062→0.120, p=6e-54)과 **엔티티**(0.772→0.894, p=1e-100)인데 판정 기준에 둘 다 없었다.
- **★ 예상 못 한 발견 — 이 문서의 Phase 1 전제가 흔들린다.** e2b→2pass 는 "온톨로지 없이
  **2패스로 쪼개기만** 한 것"인데, 그것만으로 라벨이 0.003→0.062 로 오른다. 관계만 따로,
  엔티티 목록을 주고 물으면 모델이 **스스로 Wikidata 속성명**을 쓴다(`country`·`employer`·
  `position held`·`point in time`). 라벨 종류도 1,866→935. **LLM 은 이미 Wikidata 어휘를 알고
  있었고, 1패스 프롬프트가 장황한 서술형을 유도했을 뿐**이다. → **"온톨로지 효과"의 절반은
  프롬프트 구조로 공짜로 얻을 수 있다.** T-Box 저작보다 먼저 프롬프트 구조를 의심하라.
- **★ 요인 분리(2026-08-02) — 진짜 레버는 "타입 풀을 gold 체계와 정렬"이었다.** 망라 지시만 뺀
  팔(`noexh`)로 갈라보니: 엔티티 이득의 **83%**·라벨 이득의 온톨로지 몫 **전부**가 타입 정렬에서
  나온다(p=5e-74 / p=1e-59). 반면 **"빠짐없이 뽑아라" 지시는 헛수고** — 엔티티를 346개 더 뽑지만
  엣지·라벨 기여 0(p=0.16 / p=0.69)이고 spurious 는 악화(0.566→0.579). **잡음만 늘렸다.**
  → 이 계열을 쓴다면 **망라 지시를 빼라**(`noexh` 가 `onto` 의 상위 호환).
- 상세: [DESIGN.md](DESIGN.md) 「온톨로지 가설 검증」 §(3)(7)(8)(9) · [LOG.md](LOG.md) 2026-08-01

---

## 7. ★ 지금 clone 에서 할 첫 3스텝 (구체)

**Step 1 — baseline 재현 (반나절, Gemini 소액)**
```bash
.venv/bin/python scripts/build_docred_bench.py --n 200          # 코퍼스 + gold KG
.venv/bin/ragbench index --config config/docred_graph.yaml --method graphrag_e2b
.venv/bin/python scripts/eval_extraction.py --graph storage_docred/graphrag_e2b --gold config/docred_gold.json
# 기대: 엔티티 recall ~0.77 · 엣지 recall ~0.24  ← 넘어야 할 수치
```

**Step 2 — DocRED T-Box 정의 (지식 모델링, 코드 아님)**
- **엔티티 타입** = DocRED 6종: PER · ORG · LOC · TIME · NUM · MISC (gold `vertexSet[].type` 에 이미 있음).
- **관계 타입** = Wikidata P-ID(`config/docred_rel_info.json` 91종). 각 관계의 **도메인/레인지**를 명시(예: P27 country-of-citizenship: PER→LOC, P17 country: (ORG|LOC)→LOC).
- 이걸 `SchemaLLMPathExtractor` 스키마(허용 엔티티·관계·검증)로 옮긴다 → `src/ragbench/methods/graphrag.py` 의 `graphrag_schema`(이미 SchemaLLMPathExtractor 사용) 참고.

> **실행 결과 — 손으로 쓰지 않고 데이터에서 유도했다.** 96개 관계의 도메인/레인지를 손저작하면
> 추측이라(§7 "추측 금지" 위반) **Re-DocRED train split 에서 `(head NER, P-ID, tail NER)` 빈도로
> 유도**했다([scripts/build_docred_tbox.py](../scripts/build_docred_tbox.py) → `config/docred_tbox.json`).
> 6클래스 · 96관계 · **33타입쌍**, validation 커버리지 **0.9979**, 타입쌍당 후보 중앙 12(제약 없으면 96).
> 누수 방지: 평가는 validation, 유도는 train 만. **단 is-a 계층은 만들지 않았다**(§3 의 T-Box 뼈대 미이행).

**Step 3 — 스키마 추출로 재측정 → 가설 첫 판정**
```bash
# graphrag_schema(또는 e2b에 도메인/레인지 스키마 얹은 변형)로 DocRED 재추출
.venv/bin/ragbench index --config config/docred_graph.yaml --method graphrag_schema
.venv/bin/python scripts/eval_extraction.py --graph storage_docred/graphrag_schema --gold config/docred_gold.json
# 핵심 질문: 엣지 recall 이 0.24 에서 오르나?  → 온톨로지 가설의 첫 실측 판정
```

> **실행 결과 — `graphrag_schema` 는 쓰지 않았고, 이 스텝은 문자 그대로는 미실행이다.**
> 진단([scripts/analysis/diagnose_edge_gap.py](../scripts/analysis/diagnose_edge_gap.py)) 결과 미연결 격차가
> **D1 엔티티 미포착 38.4% + D3 관계 미추출 29.3% = 67.7% 의 망라성 문제**로 나와, 타입만 강제하는
> `SchemaLLMPathExtractor` 로는 안 고쳐진다고 판단했다(§10-1 이 경고한 과제약 위험도 근거).
> 대신 **2패스 추출기 `graphrag_onto`**(망라 엔티티 추출 → T-Box 허용 P-ID 중 관계 선택 → 적합성 검증)를
> 만들었다. **그러므로 "타입 스키마만으로 엣지 recall 이 오르나"라는 이 문서의 원 가설은 여전히
> 직접 검증되지 않았다** — 인덱싱 1회면 해소된다(미해결 과제).
>
> 진단이 밝힌 것 중 처방을 바꾼 사실 셋:
> - **청크 분리는 원인이 아니다** — 200문서 전부 문서당 1청크. head/tail 은 항상 같은 청크에 있었다.
> - **엣지 recall 0.240 은 라벨을 무시한 관대한 지표** — 방향·라벨까지 요구하면 **0.003**. 관계 라벨이
>   자유 서술형 1,865종이라 P-ID 와 맞을 수 없었다.
> - **노드 타입이 전부 `개념` 으로 붕괴해 있었다** — `extract_lang: en` 인데 `normalize_type()` 이
>   한국어 타입 풀만 알아 영어 타입이 폴백됐다(엔티티 3,488개 전부).

---

## 8. 성공 기준 (무엇으로 판정하나)

> **★ 2026-08-01 개정 — 원래 기준(무라벨 엣지 recall 단독)은 온톨로지를 못 잰다.** 실측에서
> 온톨로지의 순기여는 **라벨 축에 있었고 무라벨 축엔 0**이었다. 원 기준만 보면 "효과 없음"이라는
> **잘못된 결론**이 난다. 아래처럼 축을 나눠 판정하라.

**주 지표 — 라벨 정확 엣지 recall (온톨로지 직격)**
- gold 관계쌍을 연결하고 **방향·관계 라벨(P-ID)까지** 맞아야 정답. `eval_extraction.py --tbox`.
- 무라벨 recall 은 "아무 엣지나 있으면 정답"이라 **너무 관대하다** — 단독 판정 기준으로 쓰지 마라.
- 실측 기준선: e2b 0.003 · 2pass 0.062 · **onto 0.120** · onto+교정 0.129.

**보조 지표**
- 엔티티 recall(타입별 분해 포함) · 엣지 도달가능 · **타입 적합성 위반율** · spurious 비율.
- 연결성(선행 6): 관계경로 정답성 · 다중홉 도달률 — **아직 미구현**.

**⚠️ 반드시 함께 볼 것 (전부 실측으로 데인 것)**
1. **대조군 없이 판정하지 마라.** onto 는 e2b 대비 4가지를 동시에 바꾼다(2패스·타입정렬·망라지시·
   폐쇄어휘). **2패스로 쪼개기만 한 대조군**(`graphrag_2pass`)을 반드시 함께 돌려야 귀속이 갈린다.
   실제로 "온톨로지 이득"의 절반이 대조군에서 이미 나왔다.
2. **CI·검정을 붙여라.** gold n=7236 이면 Wilson CI ±0.010, McNemar 로 쌍대검정 가능하다.
   "0.241→0.251 개선"은 붙여보니 p=0.042 경계였고 실상은 **522건 손실 / 591건 획득의 대량 교체**였다.
3. **`eval_extraction.py` 의 엔티티 recall 은 전역 병합이라 +0.03~0.06 과대계상**이다
   (gold 별칭 8.9% 가 2개 이상 엔티티에 공유). 문서 단위 실제값은 `diagnose_edge_gap.py` 로 볼 것.
4. **답변 judge 는 안 오른다(확인됨)** — 온톨로지의 이득은 답변 정확도보다 그래프 품질·해석가능성·
   노이즈 제거다. 실측 judge 0.390 으로 평면·베이스라인 그래프와 **전 쌍 무유의**(n=100).
   추출 품질이 좋아져도 답변에 안 닿는다면 원인은 **검색층**이다(onto 의 recall@4 0.79 < e2b 0.86).

---

## 9. 재사용 자산 (새로 안 만들어도 됨)

| 자산 | 역할 |
| --- | --- |
| `RagBackend`(core/interface) + 하니스 | 온톨로지 기법도 어댑터 1개 + 레지스트리 한 줄 |
| `scripts/eval_extraction.py` | 추출 그래프 ↔ gold KG 대조(엔티티·엣지 recall) |
| `scripts/build_docred_bench.py` · `config/docred_gold.json` · `docred_rel_info.json` | DocRED 코퍼스 + gold KG + P-ID 라벨 |
| `config/docred_graph.yaml` | DocRED 그래프 인덱싱 설정(로컬 e5·Gemini·en) |
|  `graphrag_schema`(SchemaLLMPathExtractor) | 타입 제약 추출의 출발점 — **DocRED 에는 아직 미실행** |
| `docker-compose.yml` (neo4j) | 형식 온톨로지 저장소(APOC+GDS) |

**2026-08-01 추가 자산**

| 자산 | 역할 |
| --- | --- |
| `scripts/build_docred_tbox.py` → `config/docred_tbox.json` | train split 유도 T-Box(6클래스·96관계·33타입쌍) |
| `scripts/analysis/diagnose_edge_gap.py` | 미연결 gold 관계를 D1/D2/D3 로 분해 + gold 타입별 recall(문서 단위) |
| `scripts/eval_extraction.py --tbox` | 라벨·방향·타입적합성·spurious 지표 |
| `graphrag_onto`(`config/docred_onto{,_repair,_noexh}.yaml`) | T-Box 강제 2패스 추출 · 방향교정 · 망라지시 제거 애블레이션 |
| **`graphrag_2pass`**(`config/docred_2pass.yaml`) | **대조군 — 귀속 분리에 필수. 온톨로지 팔과 항상 같이 돌릴 것** |
| `config/eval_docred{100,_onto,_graph,_2pass}.yaml` | QA 평가(짧은답, 평면 3종과 동일 조건) |

---

## 10. 함정 · 경고 (먼저 짚음)

1. ~~**`graphrag_schema` 가 현재 매트릭스 최하(judge 0.083, CLAUDE.md §10.7).**~~ **→ 근거 철회(2026-08-02)**: 0.083 은 210문서 중 **2문서**만 담긴 인덱스 값이었다. 완전 인덱스로 재측정하면 **0.472** 로 그래프 계열 최상위 타이다([DESIGN.md](DESIGN.md) §(16)). 단 **함정 자체는 유효** — 타입만 순진하게 강제하면 과제약 + 단일검색으로 역효과이고, 근거는 DocRED 축으로 대체한다(§(14): schema 라벨 0.099 < 우리 2패스 0.121~0.129). 온톨로지도 **검색층 하이브리드·정규화와 함께** 가야 값어치가 난다.
2. **경량 검증 전 형식(Neo4j/JVM) 무거운 투자 금지.** Phase 1 이 격차를 못 줄이면 방향 재검토.
3. **is-a 와 part-of 를 섞지 마라**(§3). 추론이 깨진다.
4. **엔티티 해소(선행 3)가 없으면** 표면형 중복이 subsumption 을 깨뜨린다 — 형식 단계 전에 정규화 필요.

**2026-08-01 실행에서 추가로 데인 것 (실측)**

5. **"변수 하나만 바꿨다"는 주장은 코드로 검증하라.** 프롬프트를 새로 쓰는 순간 패스 수·지시문·
   어휘가 함께 바뀐다. 나는 4가지를 동시에 바꿔놓고 "추출 스키마만 변수"라고 적었고, 대조군을
   돌리고 나서야 이득의 절반이 온톨로지가 아님을 알았다.
6. **T-Box 를 손으로 쓰지 마라 — 데이터에서 유도하라.** 96관계의 도메인/레인지 손저작은 추측이다.
   train split 빈도 집계로 유도하면 검증 가능하고(validation 커버리지 0.9979) 누수도 막을 수 있다.
7. **엔티티 해소는 코퍼스를 타므로 먼저 측정하라.** DocRED gold 는 coref 클러스터로 **모든 표기를
   별칭 인정**해서, 병합해도 이득이 없고 오히려 −0.007 순손실이었다(`Extreme Makeover` /
   `Extreme Makeover: Home Edition` 처럼 다른 엔티티를 뭉갠다). §10-4 는 이 코퍼스엔 해당 안 된다.
8. **채점기부터 의심하라.** `norm()` 이 ASCII 만 남겨 `Fernández`→`fern ndez` 로 쪼개지고 있었다
   (gold 154·우리 152 영향). 모델을 고치기 전에 자(尺)가 맞는지 봐야 한다.
9. **먼저 진단하고 처방하라.** "타입 제약 부재"는 가설일 뿐이었다. 분해해보니 청크 분리는 원인이
   아니었고(문서당 1청크), 격차의 67.7% 는 타입이 아니라 **망라성** 문제였다. 진단 없이 스키마부터
   붙였으면 과녁을 빗나갔다.

---

## 11. 참조

- 설계 배경: [DESIGN.md](DESIGN.md)「온톨로지 확장」(선행 6종·T-Box 3구조·환경격리·3분류)
- 추출품질 실측: [../CLAUDE.md](../CLAUDE.md) §10.1(진단)·§10.4(E2B)·§10.16(RAPTOR)
- 관련 기법: **LeanRAG**(의미집약+계층 KG, arXiv 2508.10391) — 온톨로지 계열 다음 후보
- 도구: `rdflib` · `owlready2`(OWL 추론) · Neo4j `n10s`(RDF) / SHACL(제약검증) · LlamaIndex `SchemaLLMPathExtractor`
