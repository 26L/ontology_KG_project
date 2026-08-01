# 온톨로지 확장 — 작업 지침서 (self-contained)

> **이 문서의 목적.** 온톨로지/KG 를 별도(격리) 환경에서 진행할 때의 **방향·순서·첫 스텝·성공기준**을 한 장에 담는다. clone 환경에서 이 문서만 봐도 무엇을 왜 어떤 순서로 하는지 알 수 있게 자체 완결로 쓴다. 설계 배경은 [DESIGN.md](DESIGN.md)「온톨로지 확장」, 추출품질 실측은 [../CLAUDE.md](../CLAUDE.md) §10.1·§10.4·§10.16.

---

## 0. 한 줄 방향

**"엔티티는 잡는데 관계(엣지)를 못 만든다"는 실측된 격차를, 타입 온톨로지(도메인/레인지 제약)로 좁힌다.** 단 **경량(현 스택, 의존성 0)으로 먼저 값어치를 증명한 뒤**에만 형식 온톨로지(Neo4j+추론)의 무거운 인프라로 승격한다.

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

| # | 선행 작업 | 지금 있나 | 형식 온톨로지에 필수? |
| --- | --- | --- | --- |
| 1 | **T-Box 정의** — 클래스 계층(is-a)·관계 도메인/레인지·카디널리티·공리 | ❌ 미착수(지식 모델링) | ✅ |
| 2 | **적합성 검증 추출** — mention→클래스, 도메인/레인지 위반 거부 | 부분(`graphrag_schema` 타입만) | ✅ |
| 3 | **엔티티 해소 → canonical id (A-Box)** | 설계만(DESIGN L2) | ✅ |
| 4 | **추론 가능 저장소** — RDF+OWL / Neo4j+SHACL | ❌ 미배선 | ✅ (경량은 불필요) |
| 5 | **온톨로지 인지 검색** — 타입제약 순회·subsumption | ❌ | ← 어댑터 층은 여기만 |
| 6 | **온톨로지 품질 지표** — 관계경로 정답성·spurious율 | 부분(`eval_extraction.py`) | ✅ |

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

**Step 3 — 스키마 추출로 재측정 → 가설 첫 판정**
```bash
# graphrag_schema(또는 e2b에 도메인/레인지 스키마 얹은 변형)로 DocRED 재추출
.venv/bin/ragbench index --config config/docred_graph.yaml --method graphrag_schema
.venv/bin/python scripts/eval_extraction.py --graph storage_docred/graphrag_schema --gold config/docred_gold.json
# 핵심 질문: 엣지 recall 이 0.24 에서 오르나?  → 온톨로지 가설의 첫 실측 판정
```

---

## 8. 성공 기준 (무엇으로 판정하나)

- **1차(추출 품질)**: 엣지 recall 개선(0.24 → ?), 도달가능−연결 격차 축소. `eval_extraction.py`.
- **2차(연결성 지표, 선행 6)**: 관계경로 정답성 · spurious(무관) 노드 비율 · 다중홉 도달률.
- **⚠️ 답변 judge 는 크게 안 오를 수 있다** — 온톨로지의 이득은 **답변 정확도보다 그래프 품질·해석가능성·노이즈 제거**다. judge 만 보면 실망할 수 있으니, 추출품질·연결성 지표로 판정하라.

---

## 9. 재사용 자산 (새로 안 만들어도 됨)

| 자산 | 역할 |
| --- | --- |
| `RagBackend`(core/interface) + 하니스 | 온톨로지 기법도 어댑터 1개 + 레지스트리 한 줄 |
| `scripts/eval_extraction.py` | 추출 그래프 ↔ gold KG 대조(엔티티·엣지 recall) |
| `scripts/build_docred_bench.py` · `config/docred_gold.json` · `docred_rel_info.json` | DocRED 코퍼스 + gold KG + P-ID 라벨 |
| `config/docred_graph.yaml` | DocRED 그래프 인덱싱 설정(로컬 e5·Gemini·en) |
| `graphrag_schema`(SchemaLLMPathExtractor) | 타입 제약 추출의 출발점 |
| `docker-compose.yml` (neo4j) | 형식 온톨로지 저장소(APOC+GDS) |

---

## 10. 함정 · 경고 (먼저 짚음)

1. **`graphrag_schema` 가 현재 매트릭스 최하(judge 0.083, CLAUDE.md §10.7).** 타입만 순진하게 강제하면 과제약 + 단일검색으로 **역효과**. 온톨로지도 **검색층 하이브리드·정규화와 함께** 가야 값어치가 난다.
2. **경량 검증 전 형식(Neo4j/JVM) 무거운 투자 금지.** Phase 1 이 격차를 못 줄이면 방향 재검토.
3. **is-a 와 part-of 를 섞지 마라**(§3). 추론이 깨진다.
4. **엔티티 해소(선행 3)가 없으면** 표면형 중복이 subsumption 을 깨뜨린다 — 형식 단계 전에 정규화 필요.

---

## 11. 참조

- 설계 배경: [DESIGN.md](DESIGN.md)「온톨로지 확장」(선행 6종·T-Box 3구조·환경격리·3분류)
- 추출품질 실측: [../CLAUDE.md](../CLAUDE.md) §10.1(진단)·§10.4(E2B)·§10.16(RAPTOR)
- 관련 기법: **LeanRAG**(의미집약+계층 KG, arXiv 2508.10391) — 온톨로지 계열 다음 후보
- 도구: `rdflib` · `owlready2`(OWL 추론) · Neo4j `n10s`(RDF) / SHACL(제약검증) · LlamaIndex `SchemaLLMPathExtractor`
