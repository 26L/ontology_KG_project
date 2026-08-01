# 작업 기록 (타임라인)

> 날짜별 진행 기록. 결론은 [RESULT.md](RESULT.md), 다음 할 일은 문서 하단 TODO.

---

## 작업 타임라인

> RAG 비교·검증 프로젝트(`ragbench`)의 진행 기록. 시각은 파일 최종수정 기준 근사치이며, 대부분 2026-06-29 저녁 ~ 06-30의 연속 세션이다.

### 2026-06-29 (저녁)
**설계 방향 확정 + 스캐폴딩 시작**
- CLAUDE.md를 **RAG 비교·검증 프로젝트**로 정의(처음엔 다른 프로젝트로 오해 → 신규 RAG → 문서 Q&A → 7개 기법 벤치마크로 확정).
- 비교 대상 7기법·임베딩 축·검증표 정리, **논문 부록 웹 검증**(arXiv·공식 레포).
- 공통 인터페이스 `core/interface.py` 작성. *(21:23)*

### 2026-06-30 (새벽 00~02시)
**하니스 + 베이스라인 + 코퍼스**
- 패키지/`pyproject` *(00:47)*, **Standard RAG** *(00:48)*, uv 환경.
- 공급자: Claude+OpenAI → **Google AI Studio(Gemini)** 전환, `GEMINI_API_KEY`, end-to-end 통과.
- **eval 하니스**(recall@k 등) + 결과 저장.
- 「주식회사 하울」 코퍼스 구축(동화 인물; 규정·행정·부서별·양식·통계·교육 + 채용/평가/급여/정보보안/출장/사업계획/인수인계).
- 코퍼스 생성기 `generate_large_corpus.py` *(01:56)*, **평가셋** `eval_sample.yaml` *(02:15)*.
- 검색 3종(standard/bm25/hybrid) 비교, 노이즈 토글, 유형 태그(single/multi/relational/global).

### 2026-06-30 (새벽 04시)
**코퍼스 품질 개선**
- "뼈대 문서" 지적 → **LLM으로 rich 본문 생성** `generate_rich_corpus.py` *(04:07)*, 153종 (≈$0.32).

### 2026-06-30 (오후 12~16시)
**GraphRAG + 로컬 임베딩 + 진단**
- GraphRAG 논문 정독·번역([GUIDE.md](GUIDE.md)), 구현 `methods/graphrag.py` *(12:21)* — MAX_TOKENS·nested async·임베딩 quota 해결.
- **로컬 임베딩**(multilingual-e5-small, **GPU**) 추가 → rate limit 해방.
- GraphRAG 공정 재대결(embed_kg_nodes=True + 로컬), 결과 `results/graphrag.json` *(15:47)*.
- ⭐ **그래프 진단**: 엔티티 노드에 **속성·설명·임베딩 없음** 발견 → "빈약한 그래프"가 저성능 원인.
- 그래프 품질 개선 설계안 [DESIGN.md](DESIGN.md) 작성.

### 2026-07-01 (그래프 품질 개선 — E2B + 레버 L1~L5 + Neo4j)
**빈약 그래프 → 풍부한 그래프 재구성 + 검색전략·전역강화 실험. 전 과정 로컬·무료(M2 gemma + RTX e5 + Neo4j).**
- **L1 추출기 교체**: `graphrag_e2b`(gemma4:e2b 산문추출 `이름|유형|설명` → 파싱). 210문서 3.5h → 엔티티 1,152·관계 1,376·**description 711개**(빈약 그래프는 0%).
- **L2 정규화**: 라벨/타입/이름 정규화(`normalize_type/rel/name`) 추출기 내장. 「」 병합·관계 표면형 통합. (기존그래프 수동병합은 스키마 파손 → 되돌림, 백업 `.pre_l2`)
- **L3 임베딩 점검**: 엔티티 전부 e5 임베딩 보유 확인 → **이미 정상**.
- **1차 4종 평가**(로컬 judge): global judge에서 **graphrag_e2b 1위(0.63)** — GraphRAG "global sensemaking 강점" 첫 실측. (핀포인트는 평면검색 우위)
- **재순위(E5Rerank)**: 동점 블롭 해소 → recall 0.13→0.34·relational judge 0.4→0.8 ✅ / **global judge 0.63→0.25 ❌**(top-4 컷이 breadth 죽임).
- **num_ctx 실측**: Ollama 기본 4096 절단 확정. 8GB에서 ~11~16k 가능하나 속도 대가. num_ctx=8192로도 **global 회복 실패**(0.125) → 병목은 컨텍스트 크기 아닌 "문서 4개만 투입".
- **L5 커뮤니티 요약**(`graphrag_e2b_l5`): Neo4j GDS Louvain 33군집 → gemma 요약 → 검색 주입. global **kw_recall 0.55→0.635 회복**(breadth 살아남) 하지만 **judge 0.25 그대로**(요약 노이즈).
- **Neo4j+Cypher+GDS 도입**: `docker-compose.yml`, 그래프 적재(`migrate_graph_to_neo4j.py`), 시각화·PageRank/Louvain 준비.
- **발견한 한계**: 추출기 `text[:2000]` 절단이 청크 2048과 불일치 → 긴 문서 손실(속도 위해 청크 키우며 놓침).

#### 미해결 결정 (다음 세션)
1. **검색전략**: global엔 breadth 유지 필요 → **적응형 top_n**(핀포인트=재순위 top4 / global=넓게) 확정 필요. (~12분 테스트)
2. **재구축**: truncation 수정(`text[:2000]`→넉넉히) + 청크 재설정(2048유지 vs 1024) + L5 → **한 번의 깨끗한 재구축** 후 전체 36문항 최종 비교.
3. CLAUDE.md §10.4에 1차 평가 기록됨. 재순위·num_ctx·L5·Neo4j는 추후 반영.

#### 인프라 상태 (재개용)
- Neo4j 실행 중(`docker compose up -d`, neo4j/ragbench123, :7474/:7687), 그래프 적재됨.
- 신규 코드: `methods/graphrag_e2b.py`(E2B추출·정규화·E5Rerank·L5), `config/ollama.yaml`(num_ctx 8192, chunk 2048), `scripts/{migrate_graph_to_neo4j,build_community_summaries}.py`.
- 결과: `results/local_eval/*_judge.json`, `storage/graphrag_e2b/community_summaries.json`(33요약).
- **비용 오늘 $0**(전부 로컬). Gemini 선불 잔액 유지.

### 2026-07-02 (v2 재구축 + 공정 최종비교)
**청크 1024 + truncation 수정으로 그래프 재구축 → baseline까지 동일 청크로 재평가(공정성 확보).**
- v2 그래프: 노드 1,152→2,310·커뮤니티요약 33→79(더 촘촘).
- **공정성 수정**: baseline이 예전(청크2048) 수치였음 → 3종 전부 청크1024 재인덱싱+재평가.

**최종 비교 (전부 청크1024·로컬 e5+gemma·36문항 judge)**

| 방식 | recall | kw_recall | judge | latency |
| --- | --- | --- | --- | --- |
| bm25 | 0.708 | 0.785 | 0.639 | 39s |
| **standard** | 0.863 | 0.840 | **0.750** | 38s |
| hybrid | 0.863 | 0.877 | 0.722 | 42s |
| graphrag_e2b | 0.321 | 0.593 | 0.500 | 75s |
| graphrag_e2b_l5 | 0.393 | 0.701 | 0.528 | 77s |

**유형별 judge_correct** (★ global):

| 방식 | single | multi | relational | global |
| --- | --- | --- | --- | --- |
| bm25 | 0.73 | 0.67 | 1.00 | 0.25 |
| standard | 1.00 | 0.83 | 0.80 | 0.25 |
| hybrid | 1.00 | 0.75 | 0.80 | 0.25 |
| graphrag_e2b | 0.55 | 0.42 | 1.00 | 0.25 |
| **graphrag_e2b_l5** | 0.36 | 0.67 | 0.80 | **0.38** |

- **결론**: 청크1024에서 **평면검색이 더 강해짐**(standard recall 0.69→0.86, judge 0.75) — 공정 재평가로 comparison이 실제로 바뀜. 그래프는 핀포인트 평가서 최하위. **단 graphrag_e2b_l5가 global 유일 승자(0.38 vs 전부 0.25)** — 공정 조건에서도 커뮤니티 요약의 전역 가치 생존.
- 트레이드오프 확정: **L5는 multi·global↑ / single↓** → **적응형 검색**(single=재순위 / global=L5·breadth)이 다음 스텝.
- 결과: `results/local_eval/{bm25,standard,hybrid,graphrag_e2b,graphrag_e2b_l5}_v2_judge.json`. 비용 $0.

### 2026-07-02 (심화 — 강judge 검증 → 버그 발견 → 검색층 하이브리드로 그래프 부활)
**"GraphRAG는 왜 지는가"를 5단계로 파고들어, 결국 "제대로 구현하면 이긴다"를 실측.**
1. **강judge 검증**: gemma judge가 그래프 점수를 부풀림 의심 → **Gemini judge로 재채점**. graphrag_e2b_l5 global 0.38→**0.00** 붕괴 → 약judge가 그래프를 관대하게 봤음이 드러남.
2. **강추출 검증**: "약한 gemma 추출 탓" 가설 → **Gemini로 전체 재추출**(desc 62%→**98%**, 타입 깨끗). 그런데도 그래프 judge 0.25~0.36으로 여전히 낮음 → "구조적 한계"로 **잠정 오결론**.
3. **버그 발견(사용자 반증)**: "버그 아니야?" → 진단하니 **재랭커 임베딩 버그** — 검색된 노드 내용이 `트리플 + 원문`인데 e5(512토큰)가 **앞의 트리플만 임베딩**해 정답 청크(근로기준법)를 낮게 매김. 정답이 풀에 있는데 top-k에서 탈락. → 재순위 시 트리플 제거하도록 수정(부분 회복).
4. **핵심 통찰(사용자)**: "버그가 전부 아니다 — 검색이 그래프 단일 기법이라 낮다"(의미/키워드 단일 대비 하이브리드가 이겼던 것과 동형).
5. **검색층 하이브리드**([methods/graphrag_e2b.py](src/ragbench/methods/graphrag_e2b.py) `GraphRAGE2BHybrid`): 그래프 검색 + **직접 청크 벡터검색**(standard 인덱스 재사용) **RRF 융합** → **graphrag_e2b 0.333 → hybrid 0.806**(2.4배), single 1.0·multi 0.92·relational 0.80로 **평면 수준 정밀도 회복** + global 0.38로 **연결성 강점 유지**.

**최종 비교 (Gemini 그래프·생성·judge, 버그수정 반영)**

| 방식 | judge | recall | single | multi | relat | global |
| --- | --- | --- | --- | --- | --- | --- |
| standard (평면) | 0.833 | 0.863 | 1.00 | 0.92 | 1.00 | 0.38 |
| graphrag_e2b (그래프만) | 0.333 | 0.250 | 0.36 | 0.50 | 0.20 | 0.12 |
| **graphrag_e2b_hybrid (그래프+직접벡터)** | **0.806** | 0.833 | 1.00 | 0.92 | 0.80 | 0.38 |

- **결론**: **GraphRAG 저성능 = 방법론의 구조적 한계가 아니라 ① 재랭커 임베딩 버그 + ② 단일 검색 기법.** 올바른 검색층(그래프+벡터 하이브리드 + 정상 재랭커)이면 평면 정밀도를 따라잡으며 전역·연결성을 더한다.
- 결과: `results/local_eval/*_gemini_{judge,fixed}.json`, `graphrag_e2b_hybrid_gemini.json`. 비용: Gemini 추출(thinking on)~2천원대 + 평가·재채점 소액.

### 2026-07-04 (gemma 무료 재현 + 방법론 위치 기록)
**버그수정된 코드로 gemma(로컬·무료) 재검증 → 하이브리드 효과가 모델 무관하게 재현됨.**

| 환경 | graph-only → hybrid (judge) | recall(hybrid) |
| --- | --- | --- |
| Gemini | 0.333 → 0.806 (2.4×) | 0.833 |
| **gemma** | 0.444 → 0.667 (1.5×) | **0.833** |

- **핵심**: 하이브리드 > graph-only가 **두 환경 모두 재현** → "검색층 하이브리드가 답"이 Gemini 아티팩트 아님.
- **검색 개선(recall 0.45→0.83)은 두 환경 거의 동일** — 검색은 e5(같은 임베딩)라 모델 무관. 차이나는 judge 최종값(gemma 0.667/Gemini 0.806)은 생성·판정 모델 강도 탓.
- 결과: `results/local_eval/{graphrag_e2b,graphrag_e2b_hybrid}_gemma_fixed.json`. 비용 $0.
- **방법론 위치**: 우리 검증이 "논문식인가" 정리 → CLAUDE.md §10.6(통제·애블레이션·강judge 교차검증·반증은 논문식 / 소규모 가상 코퍼스·유의성 부재는 논문 수준 아님 / 근본은 한국어·사내문서 도메인에 맞는 공개 벤치 부재).

### 2026-07-12 (연속 세션 — 공개벤치 외부검증 + HippoRAG2)
**시도·완료한 것**
- **HotpotQA 공개벤치**(n=100 다중홉) 도입 — 평면 3종 + 그래프 계열 외부검증. 중립 judge로 교정.
- **전 10기법 매트릭스**(회사 n=36) + run1/run2 **재현성**(상위4종 Δ=0). `hybrid=e2b_hybrid` 공동1위 0.806.
- **격차 원인분석**(§10.8): 연결성 아님(역설 — 회사가 더 촘촘한데 더 약함), 질문-정렬·답변스타일이 원인.
- **코퍼스 품질 실측**(§10.9): 회사 88%가 자동생성 near-duplicate(TTR 0.156). 내부 벤치 타당성 부분 흔들림.
- **용도별 2 프로필**(§11): 범용(hybrid) / 커뮤니티(graph+vector). config·docs/RESULT.md.
- **HippoRAG2 통합**(§10.10) — 공식 `hipporag` 어댑터([methods/hipporag.py]) + **e5 OpenAI호환 서버**([scripts/e5_openai_server.py])로 임베딩 통제(PPR만 변수). 내부 judge **0.806 공동1위** → "그래프 저성능=구현 성숙도" 확증.
- **HippoRAG2 외부검증**(§10.11): HotpotQA 0.640 — **25% recognition-memory JSON 실패**. 원인 판명: 트리플필터 프롬프트가 **Llama-3.3-70B DSPy튜닝**인데 Gemini로 돌림 + **e5 vs NV-Embed-v2 핸디캡**.
- **독립 논문 대조**: VLDB 2025([2503.04338]) 12기법 벤치와 결론 수렴 → 외부 타당성(§10.6 갭 부분해소).
- **논문 본문 정독**: v1(2405.14831 full — PPR·node specificity sᵢ=\|Pᵢ\|⁻¹·τ0.8·damping0.5), v2(2502.14802 §3 — Query-to-Triple, recognition memory=트리플 필터, passage 노드 contains edge, PPR 시드=구+passage).
- 아티팩트 2종: 검증 매트릭스 히트맵 · HippoRAG2 해설.

### 2026-07-21~22 (재설계 Plan A 실행 — 짧은답 프롬프트 + n=400)
**시도·완료한 것**
- **짧은답 프롬프트**(§10.12) — `answer_style: short` 스위치 하나로 전 기법 적용
  ([_common.py] `apply_answer_style` / [hipporag.py] `_ANSWER_PROMPT_SHORT`). EM/F1 을 하니스에 정식 배선.
  - **원칙 교정(중요)**: 초안 *"근거 없어도 최선 추정을 내라"* 는 **환각 지시**라 폐기.
    최종안 = 사전지식 금지 + 컨텍스트 근거만 + 근거 없으면 `NO_ANSWER` **기권**(오답과 분리 집계).
    검색 실패를 모델 암기력으로 덮으면 **검색 성능이 아니라 암기력**을 재게 된다.
  - 결과(n=100): F1 0.19~0.21 → **0.46~0.55**, EM 0.03~0.12 → **0.37~0.45**, 단어수 20.4 → 1.7.
    standard 0.552 ≈ VLDB VanillaRAG 50.8, HippoRAG2 0.521 ≈ 논문 50.3 — **순서 관계까지 재현**.
  - **예상 밖 부수효과**: 같은 n=100 에서 McNemar 유의쌍 **0/10 → 3/10**. 문장형이 judge 를
    관대하게 만들어 기법 차이를 뭉개고 있었다 → 판별력 개선의 실체는 **잡음 감소**.
- **n=400 확대** — [scripts/build_hotpot_bench.py](../scripts/build_hotpot_bench.py) 신설(`--n`).
  기존 n=100 을 **코퍼스 바이트 일치(diff 0)** 로 재현 검증 후 확대(앞 100문항은 동일 prefix).
  문항 400 · 고유문서 3,957 · 578K 토큰. 경로 분리로 n=100 자산 보존.
- **★ 평면 3종 n=400 — 프로젝트 최초의 통계적으로 유의한 우열**
  hybrid **0.623** [.575,.670] / standard **0.613** [.565,.657] / bm25 0.532 [.485,.583].
  McNemar: hybrid>bm25 **p=.00001**, standard>bm25 **p=.001**, hybrid vs standard **p=.63(차이없음)**.
  → **§10.7 교정**: "세 방법 전부 동률"은 결론이 아니라 **검정력 부족**이었다(취소선으로 보존).
  → **함의**: 하이브리드 이득은 BM25 를 더해서가 아니라 **벡터검색 자체**에서 온다. 회사 코퍼스의
  "하이브리드 > 단일"은 여기서 재현 안 됨 → §10.7 "도메인 특이적" 판단 **강화**.
- **도구 신설**: [scripts/stats_report.py](../scripts/stats_report.py)(부트스트랩 CI + McNemar — 애드혹이던 통계를 스크립트화),
  [scripts/judge_validation.py](../scripts/judge_validation.py)(judge 사람 라벨 검증 — 앵커링 방지 위해 시트에 judge 판정 미노출, 과대/과소 방향 분리 집계).
- **비용 산출(실측 토큰)**: n=400 전체 ≈ **$9**(평면 $0.51 + graphrag_e2b $2.83 + hipporag $5.40).
  HippoRAG 가 60% — 문단당 LLM 2회(NER 217tok + 트리플 505tok) + 질의당 필터 2,253tok.
  **NIM 무료 혼합안은 검토 후 기각** — 추출기 교체는 §10.5 전례상 그래프를 바꿔 n=100 과 비교 불가.
  **전 구간 Gemini 단일**로 confound 제거(승인 예산 ₩20,000).
- **Neo4j 확인**: `src/ragbench/` 내 참조 **0건** — 시각화 전용이며 파이프라인에 무관.
  지금까지 결과 중 neo4j 때문에 잘못된 것 없음. HotpotQA n=100 그래프 적재(엔티티 8,767·청크 992·
  관계 10,658; `MENTIONS` 8,767 제외 시 실질 의미관계 1,891 — `located in` 367 등).
- 아티팩트: **평가표**(CI 막대·McNemar·교정기록·한계 명시).

**★ 실패 기록 — `graphrag_e2b` n=400 인덱싱 행(hang), 2h42m 손실**
- **증상**: 프로세스는 살아 있고 소켓도 ESTAB 인데 **진행이 0**.
  실측 — `rchar` 가 68분간 **+224바이트**(125,871,903 → 125,872,127), `syscr` 45초간 +2,
  CPU 45초간 +0.07초, wchan `ep_poll`. 즉 **응답 없는 연결을 타임아웃 없이 붙들고 무한 대기.**
- **원인**: 프로세스를 죽이자 버퍼가 flush 되며 드러남 — Gemini 가 **502 Bad Gateway / 503
  UNAVAILABLE**(구글 서버측 일시 장애)을 반환, LlamaIndex 가 재시도하다 연결이 물림.
  진행바는 `Applying transformations: 0%|  | 0/1` 에서 정지. **우리 코드 버그가 아니라
  공급자 장애 + 타임아웃 부재의 조합.**
- **★ 진단 실수(반성)**: 00:27·02:00 보고에서 "정상 가동 중"이라 했는데 근거가 **ESTAB 소켓뿐**이었다.
  연결이 살아있는 것과 데이터가 흐르는 것은 다르다. **`rchar`/`syscr` 추이를 비교했으면 1시간 일찍
  잡았다.** → 앞으로 장기 작업의 생존 판정은 **누적 I/O 증가분**으로 한다(소켓 상태 금지).
- **손실**: 실진행 ~1.5h + 대기 1.2h, 중간 결과 **0**(체크포인트 없음), API 비용 ~$1~2 회수 불가.
- 로그 보존: `scratchpad/graph400_hang.log`.
- 정리 상태: 프로세스 전부 종료, 미완 `storage_hotpot400/hipporag`(24K) 삭제,
  `storage_hotpot400/` 에는 평면 3종만 남김. 작업트리 깨끗.

**미완 (다음 세션 이어받을 것)**
1. **[선행·필수] 인덱싱 견고화** — 이걸 먼저 넣지 않으면 3~4시간을 또 통째로 날린다.
   - **LLM 요청 타임아웃** 설정(현재 무한 대기 → 한 번 물리면 전체 정지)
   - **배치 체크포인트** — N건마다 중간 저장, 죽어도 재개
   - **진행 로그를 라인버퍼로** — `| tail -3` 탓에 완료 전까지 진행 상황이 안 보였다(행 감지 지연의 직접 원인)
2. `graphrag_e2b` n=400 인덱싱 재실행 → 평가 → 평가표 갱신
3. `hipporag` n=400. **착수 전 실제 출력토큰으로 비용 재산출**(₩20,000 초과 전망이면 중단·보고)
4. judge 사람 라벨 검증 50문항 — 도구([scripts/judge_validation.py](../scripts/judge_validation.py)) 준비 완료, 비용 0

#### ★ 내일 할일 (TODO)
1. **§10.11 교정(먼저)** — "HotpotQA서 HippoRAG≈Vanilla"는 **VLDB의 v1(Llama-3-8B)** 기준임을 명시. **v2 논문 자체 수치는 HippoRAG2가 HotpotQA F1 75.5·recall@5 96.3 최고**(Llama-3.3-70B+NV-Embed). "압도 못 함"은 버전·모델 의존적 → 문장 분리.
2. **HippoRAG2 외부 깨끗 재실행** — 25% 버그 해소.
   - **07-13 새벽 시도 결과(실측)**: 어댑터에 내부LLM override 추가(config `hipporag_llm_{base_url,model,key_env}`) → **NIM Llama-3.3-70B 배선 성공**. **NV-Embed-v2는 무료티어 없음**(v1·nv-embedqa-e5-v5만). ★ **HippoRAG는 OpenIE·fact를 `{LLM명}` 네임스페이스로 저장 → LLM 교체 시 전체 재인덱싱 필수**(인덱스 재사용 불가, 실측 확인). ★ **NIM 무료 40 RPM이 bulk OpenIE에 치명적** — 30문서 재인덱싱도 RateLimitError 연발, 문서당 24~62초. 991문서는 비현실적.
   - **✅ 07-13 완료(반증) — 0.640은 진짜 수치.** ① JSON-repair 추가 → 파싱에러 25→0, judge 0.640 **불변** ② nv-embed-v1(4096d) 재인덱싱 → 0.650(노이즈). **두 가설 다 반증** → "25% 저하 하한"은 틀렸고 0.640~0.650이 HippoRAG2 진짜 성능. §10.11 교정 완료. **이 TODO 종결.**
3. **RAPTOR 통합 (다음 기법 1순위) — 07-13 출처검증 완료, 착수 준비됨.**
   - **정의**: 재귀 요약 트리(비그래프). 청크→임베딩→클러스터링(GMM soft + UMAP)→클러스터를 LLM 요약=부모노드→루트까지 재귀. 검색: tree traversal / collapsed tree. arXiv 2401.18059, [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor).
   - **우리에 유리**: `BaseEmbeddingModel`/`BaseSummarizationModel`/`BaseQAModel` 상속으로 **e5·Gemini 그대로 주입**(통제 비교 유지, 기본은 OpenAI). API: `RetrievalAugmentation.add_documents(text)`/`.answer_question(q)`/`.save()`.
   - **착수 순서**: ① 설치(clone+requirements, pip패키지 여부 확인) ② `methods/raptor.py` 어댑터(커스텀 e5/Gemini 3모델 → RetrievalAugmentation; index=add_documents+save, query=answer_question+컨텍스트매핑) ③ registry+config ④ 평가(회사 핀포인트 + HotpotQA — VLDB의 "specific QA 최강" 재현되나).
   - **가설**: 계층 요약이 핀포인트에도 강한지(§10.11 새 발견). HippoRAG(PPR=옆으로 연상)와 다른 축(위로 추상화) 비교.
4. (선택) LightRAG 추가 / 논문 "new variants(연산자 재조합) ↔ 우리 e2b_hybrid" 대조.
5. **push** — 밀린 커밋 원격 반영 확인(자격증명은 로컬).

### 2026-08-01 (온톨로지 트랙 — 경량 T-Box 강제 추출, 사전등록 게이트)
> DESIGN 「온톨로지 확장」 로드맵 실행. 상세·표는 [DESIGN.md](DESIGN.md) 「온톨로지 가설 검증」.
> 범위 결정: 도메인 **DocRED**(gold 문서-KG 보유 → 직접 채점), 깊이 **2단 게이트**(경량 먼저, 통과 시에만 형식 온톨로지).

- **처방 전 진단부터** — 48%p 격차의 원인이 "타입 제약 부재"라는 건 가설일 뿐이었다. 분해 결과:
  **청크 분리 기각**(문서당 1청크 실측), D1 엔티티 미포착 0.384 · D3 관계 미추출 0.293 · D2 표면형 0.085.
  → (c)+(d) 가 과반이 아니므로 온톨로지 진행 조건 충족. 단 **D1+D3=67.7% 는 망라성 문제**라
  "프롬프트에 타입만 추가"로는 못 고침 → 2패스(망라 추출 + 제약 분류) 설계로 확정.
- **★ 가장 큰 발견 — 엣지 recall 0.240 은 라벨을 무시한 관대한 지표였다.** 방향·라벨까지 요구하면
  **0.003**. 관계 라벨이 자유 서술형 1,865종이라 Wikidata P-ID 와 맞을 수 없었다. 부수로
  **노드 타입 3,488개가 전부 `개념`으로 붕괴**(영어 추출 경로에서 `normalize_type` 폴백) 발견.
- **예상 빗나감(정직히)** — NUM recall 0.078 이 D1 의 주범일 거라 봤으나 NUM/TIME 은 D1 의 3.2% 뿐.
  실제 D1 의 62%는 LOC. 추측이 아니라 측정이 처방을 정했다.
- **T-Box 는 train split 에서 유도**(§7 추측 금지) — 6클래스/96관계/33타입쌍, validation 커버리지
  **0.9979**, 타입쌍당 후보 중앙 12(제약 없으면 96). 누수 없음(평가는 validation).
- **결과** — 라벨 정확도 **0.003→0.129**(연결된 쌍 기준 0.013→0.471), 엔티티 recall 0.769→**0.894**
  (NUM 0.078→0.750, LOC 0.712→0.877), 타입 적합성 위반 0.001, spurious 불변(0.579).
  무라벨 엣지 recall 은 0.240→0.251(교정 시 0.275) 로 **소폭**.
- **사전등록 게이트 — 주기준 실패 → Stage 2(형식 온톨로지) 진행 안 함.** 다만 실패 방식이 중요:
  ① 연결 전환율 하락은 분모(도달가능) 증가 탓이고 연결 건수는 1,739→1,993 로 늘었다
  ② 주기준으로 고른 무라벨 recall 은 **스스로 "관대하다"고 비판한 지표** — 라벨 축을 겨냥하는
  처방을 라벨 무시 지표로 잰 설계 실수. 그래도 수치를 본 뒤 기준을 바꾸지 않고 그대로 판정했다.
- **방향교정 애블레이션** — 위반의 13.2%가 단순 방향 반전. 결과를 보고 떠올린 규칙이라 기본값은
  순수 폐기, `tbox_repair` 플래그로 분리. 추출 캐시 재사용으로 **LLM 호출 0건**에 두 팔 생성.
- **QA 회귀 — 판정 불가(검정력 부족).** 동일 100문항: hybrid .480 · bm25 .460 · standard .440 ·
  **graphrag_onto .390** · graphrag_e2b .350. McNemar 10쌍 중 유의는 2쌍뿐이고 **둘 다 베이스라인
  그래프의 패배**(e2b vs hybrid p=0.007 · vs bm25 p=0.027). **onto 는 어느 기법과도 무유의**
  (vs hybrid p=0.093 · vs e2b p=0.424) → 회귀도 개선도 입증 안 됨. 의미 있는 변화는 **"평면에
  유의하게 지던 그래프가 더는 유의하게 지지 않는 위치로 이동"**. 추출 품질↑가 답변 정답률로
  곧바로 이어지진 않았다(onto 의 recall@4 0.79 < e2b 0.86 — 원인 미측정).
- **엔티티 해소(선행 3) — 실측 결과 헤드룸 없음, 구현 안 함.** ① D2 0.104 는 **과대계상**이었다
  (사례 대부분이 변형이 아니라 토큰이 우연히 겹친 다른 엔티티) → 엄격 기준 0.075.
  ② **채점기 결함 발견·수정**: `norm()` 이 ASCII 만 남겨 `Fernández`→`fern ndez` 로 쪼개짐
  (gold 154·우리 152 영향). NFKD 폴딩 적용 후 전 수치 재측정 — **효과 +0.001**(정확성 개선이지
  성능 개선 아님). ③ 보수적 변형 병합은 **순손실 −0.007** — DocRED gold 가 coref 클러스터로 모든
  표기를 별칭 인정하므로 안 합쳐도 매칭되고, 합치면 다른 엔티티를 뭉갠다. **→ 남은 격차는
  D3(망라성)에 몰려 있고 엔티티 축은 소진.**
- **★ 자기 감사에서 결함 3건 발견 — 결론 서술을 수정했다(DESIGN §(7)).**
  ① **"변수는 추출 스키마 하나"가 거짓** — onto 는 e2b 대비 4가지를 동시에 바꿨다
  (1패스→2패스로 **LLM 호출 2배** · 타입 풀 정렬 · 망라 지시 · 폐쇄 P-ID+T-Box). 라벨 이득은
  ④에 귀속되지만 **엔티티 recall 이득은 귀속 불가**. → 대조군 `graphrag_2pass`(2패스만 적용) 추가.
  ② **전역 병합 과대계상** — `eval_extraction.py` 는 코퍼스 단위 집합 대조라 문서 A 노드가 문서 B
  gold 를 맞힌 것으로 센다(gold 별칭 307개=8.9% 가 2개 이상 엔티티에 공유). 문서단위 실측은
  **e2b 0.713 / onto 0.861**(보고값 0.770/0.894). 델타는 오히려 커지나 **절대값 인용 금지**.
  ③ **추출 지표에 CI·검정이 없었다** — 붙여보니 무라벨 recall 개선은 **p=0.042 경계**이고
  `e2b만 522 · onto만 591` 의 **대량 교체**였다. 확실한 것은 라벨 축(p≈1e-240)과 방향교정 팔뿐.
  부수: QA config 재현성 복구(`config/eval_docred_*.yaml`), 파서 2칸줄 드롭은 **실측 영향 0**.
- **★★ 애블레이션이 결론을 바꿨다 — 이득의 절반은 온톨로지가 아니었다(DESIGN §(8)).**
  대조군 `graphrag_2pass`(2패스로 쪼개기만, 온톨로지 없음)를 200문서 추가 인덱싱해 귀속 분리:

  | 축 | e2b→2pass (호출 2배) | 2pass→onto (온톨로지) |
  | --- | --- | --- |
  | 엔티티 recall | p=0.63 **효과 없음** | p=1.2e-100 **전부 온톨로지** (0.772→0.894) |
  | 무라벨 엣지 recall | p=0.004 (0.241→0.252) | **p=0.78 — 기여 0** |
  | +방향+라벨 recall | 0.003→**0.062** | 0.062→**0.120** |

  - **정정 1**: 앞서 "무라벨 recall 0.241→0.251 간신히 유의"라 적은 개선은 **전부 2패스 효과**.
    물량 축에서 **온톨로지 순기여 0**.
  - **정정 2**: "라벨 43배(0.003→0.129)"는 **절반이 2패스 효과**. 온톨로지 순기여는 **약 2배**.
  - **발견**: 관계만 따로, 엔티티 목록을 주고 물으면 모델이 **스스로 Wikidata 속성명**을 쓴다
    (`country`·`employer`·`position held`·`point in time`·`part of`…). 라벨 종류 1,866→935.
    **LLM 은 이미 Wikidata 어휘를 알았고 1패스 프롬프트가 장황한 서술형을 유도했을 뿐.**
  - **반대로 엔티티 이득은 온전히 온톨로지 덕**(2패스 효과 0, 추출 엔티티 수도 e2b 와 동일한 3,337).
    T-Box 는 spurious 도 억제(2pass 0.611 → onto 0.579).
  - **★ 요인 분리 완결(08-02)** — 망라 지시만 뺀 팔(`noexh`)로 갈랐다:

    | 축 | 2패스 | **타입 정렬** | **망라 지시** |
    | --- | --- | --- | --- |
    | 엔티티 recall | 없음(p=0.63) | **+0.101 (p=5e-74)** | +0.021 (p=2.8e-09) |
    | +방향+라벨 | +0.059 | **+0.059 (p=1e-59)** | **±0.000 (p=0.69)** |

    **진짜 레버는 "타입 풀을 gold 체계와 정렬"** — 엔티티 이득 83%·라벨의 온톨로지 몫 전부.
    **"빠짐없이 뽑아라" 지시는 헛수고** — 엔티티 346개 더 뽑지만 엣지·라벨 기여 0, spurious 악화
    (0.566→0.579). 잡음만 늘렸다. → `noexh` 가 `onto` 의 **상위 호환**(엣지·라벨 동급, spurious 낮음).
    프롬프트에 망라 지시를 넣는 흔한 관행이 측정에선 값어치가 없었다.
- 신규: [scripts/analysis/diagnose_edge_gap.py](../scripts/analysis/diagnose_edge_gap.py) ·
  [scripts/build_docred_tbox.py](../scripts/build_docred_tbox.py) ·
  [methods/graphrag_onto.py](../src/ragbench/methods/graphrag_onto.py) · `config/docred_{tbox.json,onto.yaml}`.
  확장: `eval_extraction.py`(라벨/방향/적합성/spurious — 기존 무라벨 recall 0.240 불변 확인).

### 2026-08-02 (형식 온톨로지 — 게이트를 넘어 지어보고, 게이트가 옳았음을 확인)
> 사용자 판단으로 Phase 2 일부를 실제로 구축. 상세 [DESIGN.md](DESIGN.md) §(10) · [ONTOLOGY.md](ONTOLOGY.md).

- **추측 없는 유일한 경로를 골랐다** — DocRED gold 엔 **클래스 is-a 계층이 없어** 지어내면 §7 위반이고
  채점도 불가하다. 대신 **Wikidata `P1647(subproperty of)`** 로 96개 P-ID 의 **관계 계층**을 가져왔다
  (63/96 상위 보유, 우리 96종 안 82쌍: `P131 ⊑ P276`, `P112 ⊑ P170`). OWL/Turtle + owlrl RDFS 폐포.
  **클래스 계층은 여전히 비어 있다** — 형식 온톨로지의 절반은 미완이다.
- **채점에 추론 적용 → 라벨 recall 0.121→0.135**(+12% 상대). 단 이건 **시스템 개선이 아니라 채점 완화**다
  ("예측이 gold 보다 더 구체적"인 건을 인정). 자를 바꾼 것이지 그래프가 좋아진 게 아니다.
- **파이프라인에 추론 적용**(적합성 검증을 subsumption 으로, 같은 캐시·규칙만 변수·LLM 0):
  **엄격한 상위집합**(`엄격만 0건`)으로 39엣지·15라벨 구제, p=3.6e-12 유의. 그러나 **절대값
  +0.005 / +0.002 로 미미**하고 **spurious 0.566→0.578 악화**.
- **★ 결론: 형식 온톨로지 추론은 작동하지만 값어치가 실무적으로 무시할 수준이다.**
  게이트 실패 판정이 옳았음을 **Phase 2 를 실제로 지어서** 확인했다. Neo4j·SHACL·엔티티 IRI 해소로
  갈 근거는 여전히 없다. 미검증으로 남은 것은 **선행 5(온톨로지 인지 검색)** 하나다.
- 신규: [scripts/build_docred_owl.py](../scripts/build_docred_owl.py) ·
  `config/docred_{ontology.ttl,subprop.json,onto_owl.yaml}` · `eval_extraction.py --owl`.
  의존성 `rdflib`·`owlrl`(JVM 불필요).

### 2026-08-02 (KG 승격 + 시각화가 드러낸 결함 + 지침서 Step 3 판정 뒤집힘)
> 상세 [DESIGN.md](DESIGN.md) §(12)(13)(14) · [ONTOLOGY.md](ONTOLOGY.md).

- **KG 로 승격** — T-Box·A-Box 를 Neo4j 한 저장소에(엔티티 3,177·관계 2,846·클래스 6·속성 96·
  subPropertyOf 82). 기존 실험 그래프 9,759 노드는 `DR_` 네임스페이스로 보존.
  **★ 온톨로지가 실제로 일하는 곳은 질의였다** — `P276(location)` 직접 27건 → 하위 속성 추론 시
  **734건(27배)**. QA judge 는 못 올렸어도 질의 능력은 자릿수로 바뀐다.
- **엔티티 해소는 하려다 접었다(실측)** — 교차문서 중복 노드 6.4%, 그 중 gold 가 "다른 대상"이라
  한 15.3% 도 대부분 표기 차이(`u s`→`U.S`/`the United States`). **문서 스코프는 쪼개는 손해가 크다.**
  해소 자체도 축약률 1.0% — 추출기가 문서당 표면형을 거의 하나만 뱉어 병합할 게 없다.
- **시각화가 결함을 드러냈다** — 관계가 전부 `:REL` 이라 안 읽혀 APOC 동적 타입(P-ID)으로 교체.
  그러자 눈에 보인 것: ① `US -P131-> United States` 같은 **동어반복 3건**(약어 미병합의 산물 →
  QID 링킹 필요의 구체적 증거) ② `P800` **방향 오류 12건(21%)** 을 T-Box 가 못 걸름(유도된
  range 가 6클래스 전부라 제약이 공허).
- **★ 자기 지적 — "타입 적합성 위반 0.001" 은 순환논증이었다.** onto 계열은 **그 T-Box 로 위반을
  버려서** 만들어졌다. 같은 자로 걸러 같은 자로 잰 값이라 품질 근거가 아니다. 엄격 T-Box
  (`min_count=5`)를 사후 적용하면 **13.2% 위반**. 의미 있는 위반율은 T-Box 로 만들지 않은 팔에서만
  나온다(`schema40` 0.157). **제약으로 걸러 만든 산출물을 같은 제약으로 채점하지 마라.**
- **★ 지침서 Step 3 판정이 뒤집혔다** — `graphrag_schema` 1차 결과(무라벨 엣지 0.138, e2b 0.241 보다
  나쁨)는 **전적으로 `max_triplets_per_chunk=8` 캡 아티팩트**였다(gold 밀도 ~36관계/문서). 캡을 40 으로
  풀자 **0.265 로 e2b 를 유의하게 앞선다(p=9.7e-08)** → **"타입 스키마를 강제하면 엣지 recall 이 오른다"**.
  단 라벨은 우리 2패스가 낫고(0.099 vs 0.121), `strict=False` 라 적합성 강제는 이름뿐(위반 0.157).
  ⚠️ **CLAUDE.md §10.7 의 `graphrag_schema` judge 0.083(최하위)도 같은 캡으로 측정** — 캡 해제
  재측정 전까지 인용 금지.
- 신규: [scripts/build_kg_neo4j.py](../scripts/build_kg_neo4j.py) ·
  [scripts/analysis/resolve_entities.py](../scripts/analysis/resolve_entities.py) ·
  `config/docred_schema{,40}.yaml` · `graphrag_schema` 의 `max_triplets_per_chunk` 설정화.

### 2026-08-02 (외부 검증 — 문헌과 같은 자로 재기)
> 온톨로지 트랙의 모든 판단이 **자체 지표**로만 이뤄져 있었다. 공개 F1 과 대조. 상세 [DESIGN.md](DESIGN.md) §(15).

- **★ 우리 코드의 전제가 틀렸다** — `eval_extraction.py` 는 "DocRED gold 는 비망라적이라
  precision 불공정"이라며 precision 을 안 냈는데, **우리가 쓰는 건 Re-DocRED**(FN 교정판)다.
  원 DocRED 시절 전제를 물려받아 **문헌과 비교 불가능한 지표만** 내고 있었다 → P/R/F1 추가.
- **공개 기준**: 지도학습 SOTA(GLiDRE) **0.778** · GPT-5-mini zero-shot **0.186** · GPT-3.5 **0.067**
- **우리 (라벨·방향 포함 F1)**: e2b 0.004 → 2pass 0.082 → schema40 0.137 → onto 0.171 → **onto+교정 0.175**
- **★ 최고 팔 0.175 ≈ GPT-5-mini 0.186** — 우리는 **LLM zero-shot 문서수준 RE 의 정상 구간**에 있다.
- **★ 베이스라인 0.004 는 정상이 아니라 고장** — GPT-3.5 의 0.067보다 17배 낮다. 문헌이 지목한
  실패 원인(*"정답 타입과 일치하지 않는 자연어 관계 생성"*)이 우리 진단(자유 라벨 1,865종)과
  **정확히 같다** → 우리 진단이 맞았음을 외부가 확인.
- **온톨로지 처방 효과 0.004→0.175(44배)를 문헌과 같은 자로 확인.** 지도학습과는 4.5배 격차 —
  LLM zero-shot 의 알려진 한계이지 우리만의 문제가 아니다.
- **정직한 단서**: precision 은 하한(gold 밖 엔티티 낀 트리플 분모 제외), 문헌은 하니스가 달라
  **±수 포인트 비교 불가** — "같은 구간"까지가 주장 가능한 전부.
- **부채로 남김**: `§10.7` 회사 코퍼스 `graphrag_schema` 캡 해제 재검증은 착수했다가 **중단**
  (외부 검증 우선). `config/company_schema40.yaml` 준비돼 있고 인덱싱만 하면 됨.

### 2026-08-02 (★ §10.7 매트릭스 무결성 사고 — 3기법이 코퍼스 1~12%만 담긴 인덱스로 평가됨)
> 부채(“graphrag_schema 캡 해제 재검증”)를 처리하려다 **훨씬 큰 문제**를 발견했다.

- **발견 경위**: 재검증 소요시간을 추정하려고 회사 코퍼스 청크 수를 세다가 기존
  `storage/graphrag_schema` 의 docstore 가 **6청크**뿐인 걸 보고 전 인덱스를 점검.

  | 인덱스 | 청크 | 고유문서 | §10.7 judge | |
  | --- | --- | --- | --- | --- |
  | bm25 / standard / hybrid / graphrag_e2b | 376 | **210** | 0.694 / 0.778 / 0.806 / 0.389 | ✓ |
  | **graphrag_dynamic** | 65 | **25** | 0.583 | ⚠️ 12% |
  | **graphrag**(평면 트리플) | 6 | **2** | 0.222 | ⚠️ 1% |
  | **graphrag_schema** | 6 | **2** | 0.083 | ⚠️ 1% |

- **★ 내가 전날 걸어둔 경고도 틀렸다** — `graphrag_schema` 0.083 을 “`max_triplets_per_chunk=8`
  캡 아티팩트일 가능성”이라 적었는데, **캡이 아니라 인덱스가 사실상 비어 있었다.**
- **비교가 성립하지 않는 사례**: `graphrag_dynamic` 은 **25문서(12%)로 0.583** 을 받아, 210문서
  전체를 쓴 `graphrag_e2b`(0.389)보다 높게 기록돼 있다.
- **원인**: §10.7 본문의 *“재추출 없이 기존 인덱스 재사용”*. 인덱싱이 중간에 끊겨도 저장은
  되고 평가는 그걸 **조용히 재사용**한다. **자동화 실험에서 가장 위험한 건 실패가 아니라
  조용한 부분 성공이다.**
- **조치 ①(완료)**: CLI 에 **인덱스 완전성 가드** — `cli._indexed_docs`/`_warn_incomplete` 로
  **인덱싱 직후**와 **평가 전** 각각 코퍼스 문서 수와 대조해 경고. 실제 불완전 인덱스(2문서)로
  경고가 뜨고 완전 인덱스(210문서)에선 안 뜨는 것까지 확인.
- **조치 ②(진행 중)**: 불완전 3기법을 **우리 커스텀 없이**(`config/company_rebuild.yaml` —
  `gemini_extract.yaml` 과 `storage_dir` 만 다름) 재인덱싱 후 §10.7 동일 조건으로 재평가.
  → 변수는 **인덱스 완전성 하나**. (캡 40 실험은 커스텀이라 폐기: `company_schema40.yaml` 삭제)
- **⚠️ 그때까지 `CLAUDE.md` §10.7 의 `graphrag`·`graphrag_schema`·`graphrag_dynamic` 행은 인용 금지.**

### 핵심 결과 (누적)
- **하이브리드 검색이 대체로 최고**, 다중 홉·노이즈가 공통 난점.
- **GraphRAG는 현재 미결론** — 그래프가 빈약(노드 속성/임베딩/커뮤니티 요약 없음)해 공정 판정 불가(CLAUDE.md §10).
- 비용 누적 ~$5~7 (대부분 생성 LLM, 임베딩은 로컬로 $0).

### 산출물 위치
- 설계·규칙·결과 요약: `CLAUDE.md`
- 논문 정리: `docs/GUIDE.md`
- 그래프 개선 설계: `docs/DESIGN.md`
- 결과 데이터: `results/*.json` (+ `results/archive_24doc/`)
- 코퍼스: `data/company/` (+ `data/noise/`)
- 생성기: `scripts/generate_large_corpus.py`, `scripts/generate_rich_corpus.py`
