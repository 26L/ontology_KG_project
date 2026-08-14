# CLAUDE.md

> **`ontology_KG_project` — 온톨로지·지식그래프 × RAG 프로젝트**의 설계 방향·개발 규칙·현황 문서.
> Claude Code 는 이 프로젝트에서 작업할 때 이 문서의 방향과 규칙을 따른다.
> **실행 계획은 [ROADMAP.md](ROADMAP.md) · 입문 진입점은 [docs/LEARN.md](docs/LEARN.md) · 실측 기록은 [docs/FINDINGS.md](docs/FINDINGS.md).**

## 1. 프로젝트 개요

> **★ 2026-08-15 목표 재정의.** 두 트랙(RAG 벤치 / 온톨로지) 병렬 운영을 접고 **온톨로지 하나만 남겼다.**
> 동시에 산출물을 **「답변 정확도」에서 「질의 가능한 KG」로** 옮겼다.

- **현재 목표**: **질의 가능한 KG** — 산출물은 답변 문자열이 아니라 **결과집합**이다.
  주력 지표도 `judge` 가 아니라 **결과집합 recall/precision + 완전성 비율**이다.
- **왜 옮겼나**: 온톨로지는 답변 정확도 축 **네 지점(추출·추론·검색·완전열거)에서 전부 순기여 0**
  이었고 그 음성 결과는 n=400 씩 탄탄하다. **유일한 양성이 KG 질의 하나**였다([docs/ONTOLOGY.md](docs/ONTOLOGY.md) §0).
  그 축으로 목표를 옮겨야만 트랙이 성립한다.
- **살아있는 우위는 크기가 아니라 성질**이다 — **완전성 1.000 · 결정론성 1.000 · LLM 호출 0** 을
  동시에 만족하는 건 온톨로지뿐. 그게 요건인 질의(**규정·감사·컴플라이언스**)가 그 자리다.
  탐색적 질의라면 LLM 확장(F1 0.860)으로 충분하고, **이 트랙은 그 시장을 노리지 않는다.**
- **다음 관문**: **Q1 완전성 게이트**(킬 스위치) — 「완전성 1.000」은 MeSH 벤치의 대조팔이 gold
  그 자체였기에 정의상 나온 값이다. **우리 자체 추출 KG(엣지 recall 0.240)에서 성립하는지는
  아직 아무도 안 쟀다.** → [ROADMAP.md](ROADMAP.md) Q1
- **원래 문제의식**(유효): 파편적으로 흩어진 문서들에 **연결성을 부여**해 **정확한 근거**로 답하게 한다.
  아래 §2~§6·§10 의 RAG 기법 비교는 그 문제의식에서 나온 **완료·동결된 배경 결과**다 — **삭제하지
  않는다.** 음성 결과 기록이 이 프로젝트의 값어치이고, 온톨로지 트랙의 **대조군·베이스라인**이다.
- **핵심 설계**(유지): 모든 기법을 **공통 인터페이스** 뒤에 두고 동일 평가 하니스로 비교한다.
  스택: Python + LlamaIndex + Gemini + **Neo4j 5**(T-Box·A-Box 동거) + rdflib/owlrl.

## 2. 비교 대상 RAG 기법
> ⚠️ 후반부 기법일수록 최신/소수 연구다. 구현 전 **반드시 원논문·공식 레포로 알고리즘을 확인**하고, 아래 설명은 출발점으로만 사용한다. 추측으로 구현하지 말 것.

| 기법 | 한 줄 개념 | 확인 필요 |
| --- | --- | --- |
| **Standard RAG** | 벡터 검색 → top-k 청크 → LLM 생성 (베이스라인) | 낮음 — LlamaIndex 기본 |
| **GraphRAG** | 지식그래프 구축 + 커뮤니티 요약 기반 검색 (Microsoft) | 공식 구현/논문 확인 |
| **LightRAG** | 그래프 기반 경량 RAG, 듀얼레벨(로컬/글로벌) 검색 | 공식 레포 확인 |
| **HippoRAG2** | 지식그래프 + Personalized PageRank 기반(해마 모사) 검색, HippoRAG 개선판 | 논문/레포 확인 |
| **LeanRAG** | 지식그래프 + 계층적/의미 집약 기반 검색(추정) | **세부 확인 필수** |
| **CausalRAG** | 인과 그래프/인과관계를 검색에 반영(추정) | ⏸ **보류**(아래) |
| **HugRAG** | 계층적 인과 지식그래프 + **hierarchical causal gating**(계층적 인과관계 적용 + local spurious node 제거). 관계 중심 벤치마크 **HolisQA** 제안 | ⏸ **보류**(아래) |

- 각 기법은 동일한 인터페이스(아래 §4)를 구현하는 **플러그형 백엔드**로 추가한다.
- 일부 기법은 LlamaIndex에 없고 **자체 라이브러리/레퍼런스 구현**을 쓴다 → 얇은 어댑터로 공통 인터페이스에 맞춘다.

> **⏸ 범위 결정 (2026-07-28) — CausalRAG·HugRAG 완전 보류.** 리스크·비용 대비 지금 얻을 통찰이 없어 중단한다.
> - **CausalRAG**: 공식 레포는 있으나(hippoley/CausalRAG) **인과 질문 eval 이 없다** — 우리 3벤치(다중홉·단일사실·관계)에 인과형 0, 검색형 인과 QA 공개셋도 드묾 → 강점이 **측정 불가**. **인과 그래프 추출(인과≠상관)** 자체도 노이즈 큰 난제. → **MES/WMS 등 인과 도메인이 생길 때** 착수(DESIGN §3.1 "설비 정지→주문 지연"이 무대).
> - **HugRAG**: **공식 레포 미확인** → 논문만으로 추측 구현은 §7("추측 금지") 위반·불공정 비교 리스크. 제안 벤치 **HolisQA 도 공개 불확실**(방법·데이터 둘 다 없음). arXiv 2602(2026-02)라 라이브 확인 필요. → **레포+HolisQA 공개 확인 후** 재검토.
> - **결론**: 기법 축 종착점은 **RAPTOR**(계층 요약, 마지막 빈 메커니즘 계열). 그 이상은 넓이 대신 깊이(온톨로지·리포트)로.

## 3. 임베딩 방법 (비교 축)
> 여러 임베딩을 교체하며 검색 품질에 미치는 영향을 본다. 후보(미정, 결정 시 추가):

| 후보 | 메모 |
| --- | --- |
| OpenAI `text-embedding-3` (small/large) | 강력한 베이스라인 |
| Voyage AI | Anthropic 추천 임베딩 공급자 |
| 오픈소스 (예: BGE, E5, GTE) | 로컬 실행·비용 0, sentence-transformers |

> **현재 실행 기본값**: 생성·임베딩 모두 **Google AI Studio(Gemini)** — 생성 `gemini-2.5-flash`(무료 티어, 1M 컨텍스트), 임베딩 `gemini-embedding-001`(무료 티어). 키 1개(`GEMINI_API_KEY`)로 동작. (lite는 길이 제한 이슈로 제외) 비용 더 낮추려면 임베딩을 로컬 오픈소스(BGE/E5)로 교체($0). Claude(`claude-opus-4-8`/`claude-sonnet-4-6`)·OpenAI 임베딩 백엔드도 팩토리에 남겨 비교축으로 사용 가능(Anthropic은 임베딩 미제공). 정확한 모델 ID·가격은 각 공급자 문서로 확인.

## 4. 아키텍처 구상
비교 실험이 핵심이므로, **(RAG 기법) × (임베딩) × (평가셋)** 을 격자처럼 돌릴 수 있어야 한다.

```text
                 ┌─────────── 공통 코퍼스 (data/) ───────────┐
                 ▼                                            ▼
        [임베딩 백엔드 N개]                          [공통 평가셋 Q/A]
                 │                                            │
                 ▼                                            ▼
   ┌─────────────────────────────┐                  ┌─────────────────┐
   │ RAG 백엔드 (공통 인터페이스) │  ◄── 동일 질의 ──│  평가 하니스      │
   │  index(corpus) / query(q)   │  ── 답변+출처 ──►│  (지표 집계)      │
   └─────────────────────────────┘                  └─────────────────┘
     ▲   ▲   ▲   ...
   Standard GraphRAG LightRAG ...   ← 각각이 같은 인터페이스 구현
```

**공통 RAG 인터페이스(개념)** — 모든 기법이 이 계약을 따른다:
- `index(documents) -> 영속 인덱스` (구축/저장)
- `query(question) -> { answer, contexts(출처 청크/노드), metadata }`

LlamaIndex는 **Standard RAG의 기본 구현 + 문서 로딩/평가 유틸**로 활용하고, 특수 기법은 어댑터로 감싼다.

### 4.1 문서 연결성 계층 (이 프로젝트의 차별점)
단순 청크-벡터를 넘어, **문서/청크/엔티티를 노드로, 관계·참조를 엣지로** 보는 그래프 표현이 핵심이다. 기법마다 노드·엣지를 만드는 방식이 다르고, 그 차이가 곧 비교 대상이다.

```text
문서 코퍼스 ──► [추출] ──► 노드(문서/청크/엔티티) + 엣지(관계/참조/인과/계층)
                                    │
질문 ──► 검색: 벡터 유사도 + 그래프 탐색(이웃/다중홉/PageRank/인과경로)
                                    │
        컨텍스트 구성: 관련 노드 + 연결 경로 ──► LLM ──► 답변 + 출처 + 연결 근거
```

- **노드/엣지 생성**: 그래프 계열은 LLM 기반 엔티티·관계(또는 인과/계층) 추출로 엣지를 만든다. 이 추출 품질이 연결성의 성패를 좌우한다.
- **검색 = 벡터 + 그래프**: 벡터 유사도로 진입점을 잡고, 그래프 탐색(이웃 확장·다중 홉·PageRank·인과 경로)으로 **흩어진 근거를 연결**한다.
- **답변 시 연결 근거 노출**: 출처 청크뿐 아니라 **참조한 문서 간 관계 경로**를 함께 반환해, "왜 이 문서들이 답인지"를 보인다.
- **공통 인터페이스 확장**: `query()` 반환의 `metadata`에 **사용한 그래프 경로/관계**를 담아, 평가 하니스가 연결성 품질도 측정할 수 있게 한다.

## 5. 디렉토리 구조 (현재 구현)
> src 레이아웃 패키지(`ragbench`). 새 기법은 `methods/` 에 어댑터 추가 + `registry.py` 한 줄.

```text
RAG_project/
  src/ragbench/
    core/
      interface.py    # RagBackend(ABC), QueryResult, RetrievedContext  ✅
      config.py       # YAML/기본값 설정 로딩  ✅
    ingest/loader.py  # 문서 로드 (공유)  ✅
    embeddings/factory.py  # 임베딩 백엔드 (openai → voyage/bge 추가 예정)  ✅
    llms/factory.py        # 생성 LLM (anthropic 기본)  ✅
    methods/standard.py    # Standard RAG (LlamaIndex VectorStoreIndex)  ✅
    registry.py     # 이름 → 기법 매핑  ✅
    cli.py          # index / query / eval 진입점  ✅
    eval/           # 평가 하니스 — dataset·metrics·harness  ✅
  config/default.yaml   # 기법/임베딩/청킹/top-k 설정  ✅
  config/eval_sample.yaml  # 샘플 평가셋(Q/A·정답근거)  ✅
  data/            # 원문 코퍼스 (커밋 제외, 샘플 1개 포함)
  storage/         # 기법별 인덱스 영속화 (커밋 제외)
  results/         # 실험 결과·지표 (다음 단계)
  pyproject.toml   # 패키지·콘솔스크립트(ragbench)·의존성  ✅
  requirements.txt · .env.example · .gitignore  ✅
```

### 5.1 환경 구성 · 실행 (uv)

> **★ 작업 폴더는 하나다 (2026-08-15 통합)** — 이전에 ① 별도 clone ② git worktree 로 두 번 쪼갰고
> **두 번 다 대가를 치렀다**: 같은 체크리스트를 양쪽에서 한 번씩 했고, 한쪽 clone 에만 있던
> 커밋 2건이 **어느 브랜치에도 병합되지 않은 채** 남아 뒤늦게 회수해야 했다.
> **작업 폴더도 브랜치도 하나로 유지한다** — 온톨로지가 이제 본체이므로 나눌 이유가 없다.

```bash
# 1) 가상환경 + 설치
uv venv --python 3.10 .venv
uv pip install -e .

# 2) 키 설정 (생성+임베딩 = Google AI Studio)
cp .env.example .env   # GEMINI_API_KEY 채우기 (GOOGLE_API_KEY 도 인식)

# 3) 인덱싱 → 질의 → 평가 (Standard RAG)
.venv/bin/ragbench index --method standard --data data
.venv/bin/ragbench query --method standard "이 프로젝트의 목표는?"
.venv/bin/ragbench eval  --method standard --eval-set config/eval_sample.yaml
```
- 설정 변경은 `config/default.yaml`(공급자·모델·청킹·top-k) 또는 `--config` 로.
- `eval` 은 검색 지표(hit/recall@k/precision@k/MRR) + 지연 + 답변 키워드 적중을 집계해 `results/<method>.json` 에 저장(재현용).
- **검증 상태**: ✅ **end-to-end 통과** — index→query→eval 모두 동작(생성 `gemini-2.5-flash`, 임베딩 `gemini-embedding-001`, 키 `GEMINI_API_KEY`).
- **코퍼스**: `data/company/` — 가상 「주식회사 하울」 사내문서 **17종**, 문서 간 교차 참조 내장. 인물명은 동화 캐릭터, 직급은 평범.
  - 회사규정(연차·휴가·복지) / 행정(문서양식·복지법률·직원현황·경비·장비장부) / 부서별(보고서·사내규정·일정) / 양식(휴가신청서 F-101·주간보고서 F-301) / 통계(연차휴가·인력 직급·직무·부서 교차) / 교육(신입 온보딩 vs 재직 직무교육)
  - 조직: 3개 사업부(농업·인력·신사업개발) + 지원(인사·경영지원).
- **코퍼스 규모 확장 (210종)**: 손작성 규정 24종 + **생성기**([scripts/generate_large_corpus.py](scripts/generate_large_corpus.py))로 186종 추가 — 직원 프로필 33·프로젝트 계획/진행 84·월간보고 30·회의록 30·공지 8·장비확장. **사람↔프로젝트↔장비↔회의↔보고↔부서**가 촘촘히 교차 참조 → 그래프 계열이 의미를 가질 엔티티·관계 확보. (재실행 가능)
  - 효과: 건초더미가 커져 의미검색 recall **하락**(단일 1.0→0.91, 다중 0.79→0.71) — 더 현실적·변별력↑.
- 각 (손작성) 문서는 **문장형 본문**(규정·행정·부서별·양식·통계·교육: 채용·인사평가/승진·급여·정보보안·출장·사업계획·인수인계 포함).
- **현실성 강화**: ① 모든 문서에 **제정일·최종개정일**(신규 규정은 2024 제정) ② 문서 간 인용은 **코드가 아니라 문서명**(「연차 유급휴가 규정」)으로 — 문서번호는 헤더 식별용만 ③ **요일·시간 규칙을 교차로 연결**(예: 금요일 입사자→다음 주 월요일 급여서류 제출, 급여 25일 지급·휴일이면 직전 영업일, 월요일 연차→직전 주 목요일 신청, 경비 25일 18시 마감).
- **평가셋 36문항** — 유형 태그(single 11 / multi 12 / relational 5 / **global 8**). global=전역·종합형(GraphRAG 강점 영역), 정답근거가 넓어 recall@k 대신 keyword_recall·LLM-judge로 채점. `config/eval_sample.yaml`.
- **검색 3종 비교**(210문서, 36문항) — 백엔드: `standard`(의미), `bm25`(키워드), `hybrid`(벡터+BM25 RRF).

  | (recall@4; global은 kw_recall) | 키워드 | 의미 | 하이브리드 |
  | --- | --- | --- | --- |
  | 단일 | 0.818 | 0.909 | 0.909 |
  | 다중 | 0.736 | 0.708 | **0.764** |
  | 관계 | 0.900 | 1.000 | 1.000 |
  | 전역(kw) | 0.531 | 0.802 | **0.812** |

  - **하이브리드가 거의 전 유형 최고/동률.** 전역에서 **키워드 급락(0.53)** — 의미 이해 필요. 다중·전역에 개선 여지 → 그래프 차례.
  - 24문서 시절 깨끗/노이즈 비교(하이브리드가 노이즈에 더 취약 — BM25가 유사어 함정 흡수)는 `results/archive_24doc/`에 보존.
- **GraphRAG 구현·평가** ([methods/graphrag.py](src/ragbench/methods/graphrag.py)) — LlamaIndex `PropertyGraphIndex` + `SimpleLLMPathExtractor`. 구현 중 해결한 이슈: 추출/합성 LLM `max_tokens=8192`(2048이면 MAX_TOKENS), `nest_asyncio.apply()`(중첩 async), `embed_kg_nodes=False`(임베딩 3000/분 한도 회피).

  **4종 비교 결과 (210문서, 36문항, recall은 global 제외)**:

  | 방식 | recall | keyword_recall | latency |
  | --- | --- | --- | --- |
  | bm25 | 0.80 | 0.80 | 3.2s |
  | standard | 0.84 | 0.94 | 3.3s |
  | **hybrid** | **0.86** | 0.92 | 3.4s |
  | graphrag | **0.24** | 0.67 | **10.6s** |

  - ⚠️ **GraphRAG가 크게 패배**(recall 0.24, 3배 느림). **정직한 원인 분석**:
    1. **`embed_kg_nodes=False`로 검색기를 약화**시킴(임베딩 할당량 회피용 타협) → 벡터 랭킹 없이 키워드/엔티티 매칭만 → 관련 청크 다수 누락, 답변이 "확인 불가/참조 바람"으로 회피. **가장 큰 요인이며 GraphRAG의 본래 성능이 아님.**
    2. 우리 평가셋은 **핀포인트 사실·다중 홉** 중심 — GraphRAG의 강점은 **전역 sensemaking**("주요 주제는?"). 그런데 global조차 kw 0.72로 평면(0.81) 못 넘음.
    3. recall@k가 그래프의 무랭킹 대량 검색과 안 맞음.
  - **공정 비교를 위한 TODO**: `embed_kg_nodes=True`(벡터 랭킹 노드 검색)로 **throttle 하여 재인덱싱** 필요. 현재 결과는 "할당량 회피용 약화 config"의 GraphRAG임을 명시.

  **★ 공정 재대결 (3대 원인 모두 해소)** — rich 코퍼스(210, LLM 본문 생성) + `embed_kg_nodes=True` + **로컬 임베딩(multilingual-e5-small, GPU)** 으로 rate limit 제거. 4종 동일 임베딩(local) 비교:

  | 방식 | recall@k | keyword_recall | latency |
  | --- | --- | --- | --- |
  | bm25 | **0.80** | 0.76 | 3.4s |
  | standard | 0.69 | 0.87 | 3.4s |
  | hybrid | 0.78 | 0.84 | 3.0s |
  | graphrag | **0.30** | 0.67 | **10.6s** |

  - **GraphRAG가 공정 config로도 recall 최하·3배 느림.** 단, **recall@k는 그래프 검색에 구조적으로 불리**(연결 노드 다수를 무랭킹 반환 → top-4 출처 매칭에 안 맞음). keyword_recall(답변 품질)은 graphrag도 relational 1.0/multi 0.75로 답변 자체는 무난.
  - **결론**: 이 도메인(연결 사내문서 + 핀포인트 사실 질의)에선 **평면 검색(bm25/hybrid)이 그래프보다 정확·빠름** — 공정 조건에서도. GraphRAG 강점(전역 sensemaking)은 평가셋이 핀포인트 중심이라 안 드러남.
  - **남은 공정성 보강**: recall@k 대신 **LLM-judge(답변 정답성)** 로 재채점해야 그래프 검색 편향 제거. (`eval --judge`)
  - 인프라: 로컬 임베딩 백엔드 추가([embeddings/factory.py](src/ragbench/embeddings/factory.py) `local`), `config/local.yaml`. GraphRAG 이슈 추가 해결: `embed_kg_nodes=True`는 임베딩 rate limit 유발 → 로컬 임베딩으로 회피.
- 평가 도구: `eval --judge`(LLM-as-judge), `compare`(파일명 라벨 비교표). 결과: `results/{standard,bm25,hybrid}_{clean,noise}.json` (6종).
- **노이즈 토글**: `data/noise/`(별도 폴더, 5종 — 무관 문서·유사어 함정·구버전 충돌)을 두어 켜고 끄기 쉽게 함.
  - 깨끗(기본): `ragbench index` → `data/company`만. / 노이즈 포함: `ragbench index --data data` → company+noise(28문서).
  - **노이즈 영향**(측정됨): recall@4는 유지되나 keyword_recall 0.977→0.955·MRR·precision 하락. spurious 노드(`외부_세미나_후기`=타사 100만원, `연차규정_2023_폐지본`=구 수치)가 top-k에 침투 → LeanRAG·HugRAG의 노이즈 제거 강점을 잴 대상 확보. 노이즈 결과 기록: `results/standard_noise.json`(gitignore — 로컬 재현용).
- **주의**: 생성 모델 `gemini-2.5-flash`는 thinking에도 출력 토큰을 써서 `max_tokens`가 작으면 `MAX_TOKENS`로 조기 종료됨 → `config/default.yaml`에서 2048로 설정.

## 6. 평가 / 검증 (이 프로젝트의 핵심)
- **공정 비교**: 모든 기법이 같은 코퍼스·같은 질문셋·같은 생성 LLM을 쓰고, **임베딩/기법만 변수**로 둔다.
- **확정 지표** (실제 계산·사용 중 — [eval/metrics.py](src/ragbench/eval/metrics.py)·[harness.py](src/ragbench/eval/harness.py)):
  - **답변 품질(주력)**: **`judge_correct`(LLM-as-judge)** ← 아래 §6.0 · 보조 `keyword_recall`
  - 검색 품질(보조): `hit`, `recall@k`, `precision@k`, `MRR` — *그래프 계열엔 구조적 불리(§6.0)라 참고용*
  - 비용/성능: `latency_s`
- **향후 후보(미구현)**: nDCG, faithfulness(근거 충실도), 인용 정확성, 토큰/API 비용, 인덱스 크기.
- **재현성**: 실험 설정과 결과를 `config/`·`results/`에 기록해 동일 조건 재실행 가능하게.

### 6.0 LLM-as-judge — 이 벤치마크의 주력 채점 기준 ★
> 구현 [eval/judge.py](src/ragbench/eval/judge.py) · 실행 `ragbench eval --judge` · 질문당 LLM 1회(비용 有)

- **정의**: 「질문 + 참조 정답(reference_answer) + 모델 답변」을 judge LLM에 주고, **핵심 사실이 일치하면 1, 아니면 0**만 출력하게 해 이진 채점. 평가셋의 `reference_answer`가 정답 기준(36/36 사실 기반).
- **★ 왜 recall@k가 아니라 judge가 주력인가**: recall@k는 검색된 top-k의 **출처 파일명**을 정답 근거와 매칭한다. 그런데 그래프 계열은 ① **무랭킹으로 다량 반환**해 top-k 매칭에 안 맞고 ② **HippoRAG는 원문 문단만 반환(파일명 소실)** 해 recall@k 산출 자체가 불가. → recall@k는 **기법에 따라 구조적으로 불리**하다. judge는 "**최종 답이 맞았나**"만 보므로 검색 방식 편향이 없다. (그래프 기법 평가는 judge·keyword_recall로 한다 — §10.4·§10.10)
- **신뢰성 교차검증(중요)**: 초기 약judge(로컬 gemma)가 **그래프 점수를 부풀렸음**을 발견 → **강judge(Gemini)로 재채점**하니 결론이 뒤집힘(global 0.38→0.00). 이후 전 실험은 **강judge 기준**으로 통일(§10.5).
- **도메인·언어 중립화**: 초기 프롬프트가 *"사내문서 기반 질의응답 채점"* 이라 영어 공개벤치(HotpotQA)에 부적합 → **도메인·언어 중립 문구로 교정**. 교정 후 재채점해도 결론 불변(0.71→0.69 등 노이즈 내) → 언어 confound 없음 확인(§10.7).
- **★ 사람 라벨 검증 완료(2026-07-28)**: judge↔사람 **Cohen's κ=0.920**(거의 완전 일치, §10.13). 주력 지표에 사람 근거가 붙어 아래 한계 ①이 해소됨.
- **★ 객관 지표 상관도 확인(2026-07-31)**: 짧은답 조건 HotpotQA n=400×4기법(풀 n=1600)에서 **r(judge,F1)=0.902**(point-biserial) · judge=1 의 F1 0.880 vs judge=0 의 0.016. → judge 는 **사람(κ=0.92)·객관 F1(r=0.90) 양쪽으로 삼각검증**됐다. (문장형 답변에선 발산 → **짧은답 조건이 수렴시킨다.** [VALIDATION.md](docs/VALIDATION.md) 3.1)
- **정직한 한계**: ~~① judge↔사람 라벨 상관 미검증~~ **→ κ=0.92로 해소(§10.13)** ② 논문 수치와 **메트릭이 다름**(논문 F1 vs 우리 judge) → 절대값 직접 비교 불가(§10.11) ③ n=36~100이라 **±0.05 흔들림**·유의성 부족(§10.6) ④ judge도 LLM이라 생성모델과 같은 계열이면 편향 가능(그래서 강judge 교차검증이 필수).

### 6.1 검증표 (기법별 특징점 × 검증 포인트)
> 각 기법이 **문서 연결성**을 어떻게 모델링하고, 어떤 질문 유형에 강할 것으로 기대되며, 무엇으로 검증할지를 한눈에. 실제 수치는 실험으로 채운다(아래는 가설).

| 기법 | 연결성 모델링 | 기대 특징점·강점 | 핵심 검증 포인트 |
| --- | --- | --- | --- |
| **Standard RAG** | 없음 (독립 청크 벡터) | 단순·빠름, 단일 사실 질의 | 베이스라인 — 단일 질의 정확도/지연/비용 |
| **GraphRAG** | 엔티티-관계 KG + 커뮤니티 요약 | 광범위·종합형(global) 질문, 주제 요약 | global 질문 답변 품질, 커뮤니티 요약 유용성 |
| **LightRAG** | KG + 벡터 이중, 듀얼레벨 | 경량·증분 갱신, 로컬+글로벌 균형 | 인덱싱 비용/속도, 증분 갱신, 검색 적중 |
| **HippoRAG2** | KG + Personalized PageRank | **다중 홉(multi-hop)** 연상, 분산 근거 연결 | multi-hop 정답률, 연결 경로 정확성 *(확인필요)* |
| **LeanRAG** | 의미 집약 + 계층 KG | 중복·노이즈 억제, 계층적 요약 검색 | 노이즈 감소율, 계층 검색 효과 *(확인필요)* |
| **CausalRAG** | 인과 그래프 | 원인-결과/이유형 질문, 환각 감소 | 인과형 질문 정확도, faithfulness *(확인필요)* |
| **HugRAG** | 계층적 인과 KG + causal gating | 관계 중심 질문, spurious 노드 제거 | HolisQA류 관계 질문 성능, 노이즈 제거 효과 *(확인필요)* |

> **연결성 전용 지표(검토)**: 관계 경로 정답성, 다중 홉 근거 도달률, 불필요 노드(spurious) 비율 — 단순 recall@k로는 안 잡히는 "연결성 품질"을 측정하기 위함.

## 7. 개발 규칙

> **★ RAG 기법·평가 축 작업은 [docs/RAG_IMPROVE.md](docs/RAG_IMPROVE.md) 의 5단계 루프를 따른다** (2026-08-15 신설).
> **0 프로토콜 고정 → 1 논문 이해 → 2 구현 → 3 검증 → 4 평가 개선.** 각 단계에 **통과조건(verify)** 이 붙어 있고,
> **평가 개선은 루프의 끝이 아니라 다음 사이클의 진입조건**이다 — 자가 그 기법을 못 재면 구현해도 결과를 못 읽는다.
> 아래 6줄은 그 루프의 **단계 2(구현)** 규칙이며 계속 유효하다.

- **공통 인터페이스 우선**: 새 RAG 기법은 반드시 §4의 인터페이스를 구현하는 어댑터로 추가. 평가 하니스는 기법을 몰라야 한다.
- **구현 전 출처 확인**: 각 기법은 원논문/공식 레포를 먼저 확인하고 구현. **알고리즘을 추측으로 작성하지 않는다.**
- **설정 분리**: 기법·임베딩·모델·청킹·top-k 등은 설정 파일/환경변수로. 하드코딩 금지.
- **비밀키 관리**: API 키는 `.env`, `.gitignore`에 `.env`·`data/`·`storage/` 추가. 키 커밋 금지.
- **점진적 추가**: 먼저 Standard RAG로 평가 하니스를 끝까지 검증한 뒤, 기법을 하나씩 붙인다.
- **단순함 우선**: 비교에 필요 없는 추상화는 만들지 않는다.

## 8. 열린 결정 (Open Questions)
> 2026-08-02 갱신 — 대부분 해소됐다. **닫힌 것과 열린 것을 구분해 적는다.**

**✅ 닫힘**

| 결정 | 결론 |
| --- | --- |
| 평가 코퍼스·질문셋 출처 | **자체 + 공개 3축 병행** — 자체(사내문서 210·36문항)로 도메인 특성, 공개(SQuAD·HotpotQA·Re-DocRED 각 n=400)로 일반성. §10.12~10.16 |
| 평가 지표·자동 채점 | **LLM-as-judge 주력**(보조 keyword_recall·recall@k). 사람 라벨과 **κ=0.920** 으로 검증 §10.13. 추출 품질은 **공식 DocRED F1/Ign F1** DESIGN §(17) |
| 그래프 저장소 | **Neo4j 5 + APOC** — T-Box·A-Box 동거까지 실제 적재 완료. DESIGN §(12) |
| 논문·공식 레포 출처 | 확보 완료(부록 A). HippoRAG2·RAPTOR 는 **공식/원저자 알고리즘으로** 구현 |
| 결과 시각화/리포트 형식 | **README 「핵심 결과」 = 한 장 요약**, 상세는 주제별 6문서. 이 절 자체가 그 산출물 |

**⏸ 의도적 보류 (근거 있음)**

- **HolisQA**(HugRAG 제안) — HugRAG 공식 레포·데이터 둘 다 미공개. §2 범위 결정과 함께 보류.
- **CausalRAG / HugRAG** — 인과형 질문 평가셋이 없어 **강점을 측정할 수 없다.** MES/WMS 같은 인과 도메인 데이터가 생기면 착수.

**★ 계획과 실제가 갈린 지점 (정직히)**

- **임베딩은 「비교 축」이 아니라 「통제 변수」가 됐다.** §1·§3·§4 는 `(기법) × (임베딩) × (평가셋)`
  격자를 약속했지만, 실제로는 **로컬 e5-small 로 고정**하고 기법만 변수로 뒀다. 이유는 타당하다 —
  임베딩이 같이 바뀌면 **결과 해석이 불가능**해진다(§10.10 에서 HippoRAG 를 굳이 e5 로 통일한 이유).
- **다만 축을 아예 안 재본 건 아니다**: HotpotQA 에서 e5-small(384d) → **NV-Embed-v1(4096d)** 로
  바꿔 재인덱싱했더니 judge **0.640 → 0.650**(Δ+0.010, 노이즈). **임베딩을 10배 큰 것으로 바꿔도
  답변 정확도는 안 변했다** (§10.11). 이 도메인에서 임베딩은 병목이 아니다.
- **남은 열린 결정은 사실상 이것 하나** — 임베딩 축을 제대로 격자로 돌릴 것인가.
  위 단발 결과가 "이득 작음"을 시사하므로 **우선순위는 낮다.**

## 9. 다음 단계

> **★ 이 절은 아카이브다. 현행 계획은 [ROADMAP.md](ROADMAP.md) 에 있다** (2026-08-15).
> 아래는 RAG 기법 비교 트랙의 원 로드맵 6항목과 그 처리 결과이며, 기록으로 남긴다.
>
> 2026-08-02 갱신 — **원래 로드맵 6항목은 전부 처리됐다.** 측정 단계가 포화 상태다.

| # | 원 계획 | 결과 |
| --- | --- | --- |
| 1 | 공통 인터페이스 + 평가 하니스 + Standard RAG 끝단 검증 | ✅ 완료 |
| 2 | 평가 코퍼스·질문셋 확장 | ✅ 완료 — 자체 210문서·36문항 + 공개 3축 각 n=400 |
| 3 | 임베딩 백엔드 2~3개로 임베딩 축 비교 | **⚠️ 방향 변경** — 축이 아니라 **통제 변수**로 고정(§8 「계획과 실제가 갈린 지점」) |
| 4 | 그래프 계열 → HippoRAG2 → 나머지 기법 추가 | ✅ 완료 — **RAPTOR 로 기법 축 마감**(평면·그래프·계층 3계열 충족). LightRAG·LeanRAG 미착수, CausalRAG·HugRAG 보류 |
| 5 | 전체 격자 실험 + 결과 리포트 | ✅ 완료 — 6기법 × 3축 매트릭스(§10.16) + README 「핵심 결과」 |
| 6 | 온톨로지 확장 | ✅ 완료 — 선행 6종 중 **4종 완주 · 1종 부분 · 1종 성격 변경**. 사전등록 게이트 **실패** 판정까지. [docs/ONTOLOGY_PHASE1.md](docs/ONTOLOGY_PHASE1.md) §(0)~(18) |

### 그래서 남은 것 — **측정이 아니라 적용**

1. **★ 실제(지저분한) 문서로 재검증** — 이 프로젝트에 남은 **가장 큰 미완**이다.
   §10.2 가 스스로 경고한 바로 그것: 지금까지의 자체 수치는 *가상 코퍼스 + 깨끗한 「문서명」
   상호참조*가 만든 **상한값(best-case)** 이다. 실제 조직 문서는 참조가 암시적·부분적·지저분해
   **연결성 이득에 갭이 생긴다.** 공개벤치 3축이 일반성을 일부 메웠으나 그건 위키피디아·영어다.
   → **필요한 것은 코드가 아니라 진짜 문서 한 벌.**
2. 임베딩 축 격자 (우선순위 낮음 — §8 의 단발 실측이 "이득 작음"을 시사)
3. LightRAG·LeanRAG 추가 (기법 축은 이미 3계열이 다 차 있어 한계효용 낮음)
4. MES/WMS 인과 도메인 → CausalRAG·HugRAG 재개 (데이터가 생기면)

## 10. 배운 점 · 한계점 → [docs/FINDINGS.md](docs/FINDINGS.md)

> 실측 기록 **§10.1~10.17 은 [docs/FINDINGS.md](docs/FINDINGS.md) 로 분리**했다(2026-08-02, §10.17 은 08-07 병합 시 이관).
> 이 문서는 설계·규칙·현황을 담는 **지침서**인데 실측 기록이 절반 이상(408/712줄)을 차지해
> 성격을 해쳤다. **절 번호는 그대로**라 `§10.7` 식 인용은 계속 유효하다.

| 알고 싶은 것 | 어디 |
| --- | --- |
| 기법별 실측 수치·교정 이력 (§10.1~10.17) | [docs/FINDINGS.md](docs/FINDINGS.md) |
| 결론 요약 · 용도별 프로필 | [docs/RESULT.md](docs/RESULT.md) |
| 검증 설계 · 재개 계획 | [docs/VALIDATION.md](docs/VALIDATION.md) |
| 온톨로지 트랙 | [docs/ONTOLOGY.md](docs/ONTOLOGY.md) → [PHASE1](docs/ONTOLOGY_PHASE1.md) · [PHASE2](docs/ONTOLOGY_PHASE2.md) |

> ⚠️ **인용 전 주의**: §10 은 시간순이라 **뒤 절이 앞 절을 교정한다**
> (§10.5 가 §10.1~10.4 를, §10.12 가 §10.7 을, ONTOLOGY_PHASE2 §(16)이 §10.7 하위 3행을,
> **2026-08-07 재검증이 §10.7 의 「global 역전」과 §10.8 의 「격차 0.02」를** 뒤집었다).

## 11. 사용 프로필 — **기본값은 `hybrid` 하나다**
> **★ 2026-08-07 개정.** 이전 판은 "용도별 두 프로필"이었는데, **커뮤니티 프로필의 근거 두 줄이
> 재검증에서 무너졌다.** 지금은 **측정된 기본값 하나 + 미검증 가설 하나**다.
> 상세·명령: [docs/RESULT.md](docs/RESULT.md) · 근거 [docs/FINDINGS.md](docs/FINDINGS.md) §10.7~10.8.

| | 범용 ✅ **측정됨** | 커뮤니티 ⚠️ **미검증 가설** |
| --- | --- | --- |
| 기법 | `hybrid`(벡터+BM25) | `graphrag_e2b_hybrid`(그래프+벡터) |
| 언제 | **기본값.** 일반 QA·핀포인트·다중홉, 연결 약함 | 사람이 쓴 **진짜** 연결 문서 + global 다수 — **그 조건에서 아직 못 재봤다** |
| 그래프 추출 | 불필요·최고속 | 필요·느림 |
| config | `config/profile_general.yaml` | `config/profile_community.yaml` |

- **범용 근거**: 내부 judge 0.806(성숙군 동급 — **n=36이라 상위군은 통계적 구분 불가, 순위 주장 아님**)·최고속, 외부 HotpotQA 동률. **이건 그대로 유효하다.**
- ~~**커뮤니티 근거**: global서 그래프 역전(0.375>0.25), 외부 다중홉서 평면과 동급(격차 0.42→0.02).~~
  **→ 둘 다 철회.** ① 0.375 vs 0.25 = **3/8 vs 2/8, 문항 하나**(McNemar **p=1.000**), 재실행하면 뒤집힘.
  게다가 **추천 기법 `e2b_hybrid` 의 global 은 2/8 로 `hybrid` 와 동일** — 「역전한 기법」과 「추천한 기법」이 달랐다.
  ② 0.02 는 **그래프 4종 중 최고를 고른 값**이고, **n=400 에선 격차가 0.111 로 다시 벌어진다**(e2b 0.512 vs hybrid 0.623).
- **살아남은 것**: 그래프를 얹어도 **나빠지지 않는다**(e2b_hybrid 0.806 = hybrid). 선택은
  "정확도를 사느냐"가 아니라 **"그래프 추출 비용을 내느냐"** 다.
- **재개 조건(§10.9)**: 우리 코퍼스는 **자동생성 near-duplicate + global n=8** 이라 가설을 잴 수 없다.
  **사람이 쓴 진짜 조직 문서 + global n≥50** 이 필요하다 — §9-1·[ONTOLOGY.md](docs/ONTOLOGY.md) §12.5 와 **같은 조건**이다.

## 부록 A. 논문 · 공식 구현 레퍼런스
> 2026-06 웹 검증 완료. 구현 시 각 논문·레포의 알고리즘을 1차 근거로 사용한다.

| 기법 | 논문 | arXiv | 공식 구현 |
| --- | --- | --- | --- |
| Standard RAG | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020) | [2005.11401](https://arxiv.org/abs/2005.11401) | — |
| GraphRAG | Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* | [2404.16130](https://arxiv.org/abs/2404.16130) | [microsoft/graphrag](https://github.com/microsoft/graphrag) |
| LightRAG | Guo et al., *LightRAG: Simple and Fast Retrieval-Augmented Generation* | [2410.05779](https://arxiv.org/abs/2410.05779) | [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) |
| HippoRAG | Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs* (NeurIPS 2024) | [2405.14831](https://arxiv.org/abs/2405.14831) | [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) |
| HippoRAG2 | Gutiérrez et al., *From RAG to Memory: Non-Parametric Continual Learning for LLMs* (ICML 2025) | [2502.14802](https://arxiv.org/abs/2502.14802) | [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) |
| LeanRAG | *LeanRAG: Knowledge-Graph-Based Generation with Semantic Aggregation and Hierarchical Retrieval* (2025) | [2508.10391](https://arxiv.org/abs/2508.10391) | [RaZzzyz/LeanRAG](https://github.com/RaZzzyz/LeanRAG) |
| CausalRAG | Wang et al., *CausalRAG: Integrating Causal Graphs into Retrieval-Augmented Generation* (ACL 2025 Findings) | [2503.19878](https://arxiv.org/abs/2503.19878) | [hippoley/CausalRAG](https://github.com/hippoley/CausalRAG) |
| HugRAG | *HugRAG: Hierarchical Causal Knowledge Graph Design for RAG* (2026) | [2602.05143](https://arxiv.org/abs/2602.05143) | 공개 레포 미확인 |

**관련 벤치마크 · 서베이**
- **HolisQA** — HugRAG 논문이 제안한 관계·전체이해 중심 QA 평가셋. 공개 형태·라이선스는 논문/레포에서 확인 후 채택 검토(§8).
- **In-depth Analysis of Graph-based RAG (VLDB 2025)** — [2503.04338](https://arxiv.org/abs/2503.04338) · [github/JayLZhou/GraphRAG](https://github.com/JayLZhou/GraphRAG). 12기법×11데이터셋 통합 벤치. 우리 결론과 수렴(§10.11) — 외부 타당성 근거.

**온톨로지 × RAG** — 2026-08-07 원문 확인. 상세 대조는 [docs/ONTOLOGY.md](docs/ONTOLOGY.md) §12.

> ⚠️ **이 축의 문헌은 우리와 정반대 결론이다**(전부 큰 개선 보고). 조건이 넷 다 달라서 그렇고,
> 그 분해가 ONTOLOGY.md §12.1 에 있다. **우리 음성 결과를 인용할 때 §12.4 의 좁힌 문장을 함께 쓴다.**

| 논문 | arXiv / PDF | 공식 구현 | 메모 |
| --- | --- | --- | --- |
| **OG-RAG** (EMNLP 2025, Microsoft) — 도메인 온톨로지 기반 하이퍼그래프 검색 | [2412.15235](https://arxiv.org/abs/2412.15235) | [microsoft/ograg2](https://github.com/microsoft/ograg2) | fact recall +55%·correctness +40%. **단 vanilla RAG 대비** — RAPTOR 대비는 +0.03~0.14(§12.2). 위키피디아를 **일부러 회피**한 실험설계 |
| **Ontologies to the Rescue!** — SPARQL 을 온톨로지로 검증→LLM 수리 | [2405.11706](https://arxiv.org/abs/2405.11706) | — | 정확도 54%→72%. **검색층이 아니라 질의 생성층** |
| **ODKE+** — 타입별 온톨로지 조각 동적 생성·프롬프트 주입 | [2509.04696](https://arxiv.org/abs/2509.04696) | — | 195술어·1,900만 사실·정밀도 98.8%. 우리 지점 ①(추출)과 같은 층 |
| **RELATE** — LLM 추출 관계를 표준 술어로 매핑 | [2509.19057](https://arxiv.org/abs/2509.19057) | — | ChemProt acc@10 94%. 우리 「라벨 정확도」 축과 대응 |
| **RAG and Ontologies: A Literature Review** (U Toronto 2025) | [PDF](https://eil.mie.utoronto.ca/wp-content/uploads/2025/09/ONTOLLM_2025_Aug20v11.pdf) | — | 4,641편→20편 정독. **20편 중 음성 결과 0편** — 출판 편향 근거(§12.3) |

**온톨로지 기초 (입문)** — [W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/) · [Intro to Description Logics (Telecom Paris)](https://perso.telecom-paristech.fr/bloch/OptionIA/IA301-Lecture1-IntroDL-OWL.pdf) · [Quick Intro to DL (TU Dortmund)](https://logic-in.cs.tu-dortmund.de/storages/logic-in-cs/r/jean_christoph_jung/KRTut23Part2.pdf)
