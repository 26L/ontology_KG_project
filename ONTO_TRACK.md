# 온톨로지 트랙 작업 폴더

> **이 폴더는 `26L/RAG_project` 의 git worktree 다.** 별도 clone 이 아니라 **같은 저장소를 공유**한다 —
> `git branch -a` 로 main 을 포함한 모든 브랜치·이력이 여기서도 보인다.
> **RAG 본체와 온톨로지 작업을 섞지 않기 위한 작업 공간 분리**이지, 저장소 분리가 아니다.

## 배치

| 경로 | 브랜치 | 역할 |
| --- | --- | --- |
| `/home/rokey/up_project/rag_project` | `main` | **RAG 벤치마크 본체.** 기법 비교·평가 하니스·공개벤치 3축 |
| `/home/rokey/up_project/onto_track` *(여기)* | `onto/track` | **온톨로지 트랙 전용.** T-Box·OWL 추론·MeSH·KG 질의 |

```bash
git worktree list      # 두 작업 폴더 확인
git log --oneline main # 여기서 main 이력을 그대로 읽을 수 있다
```

## ★ 왜 worktree 인가 — 지난 폴더 분리의 실패에서

2026-08-07 이전에는 `~/your-project` 에 **별도 clone** 을 두고 작업했다. 그 대가가 실측됐다:

- **같은 Phase 1~5 체크리스트를 양쪽에서 한 번씩 했다** (VALIDATION.md 기록).
- 다른 clone 에 있던 판단(*"그래프 × DocRED 는 무랭킹 구조적 불리라 우선순위↓"*)이 **안 보여서**,
  이미 끝난 결정을 *"순서상 빠뜨린 것 같다"* 고 잘못 말했다.
- VALIDATION.md 두 벌이 갈라져 「머지 없이 교차참조」라는 우회를 써야 했다.

**worktree 는 이 셋을 전부 막는다** — 저장소가 하나라 브랜치·커밋·결정이 양쪽에서 다 보인다.
격리되는 것은 **작업 디렉토리와 파이썬 환경**뿐이다.

## 환경

독립 venv. **의도적으로 가볍다(276M)** — `torch`/`sentence-transformers`/`umap` 미설치.

```bash
cd /home/rokey/up_project/onto_track
.venv/bin/python -c "import ragbench, rdflib, owlrl, neo4j; print('OK')"
```

| 설치됨 | 미설치 (필요할 때 추가) |
| --- | --- |
| `ragbench`(-e) · `llama-index` · `rdflib` 7.6 · `owlrl` 7.6 · `neo4j` 6.2 | `torch` · `sentence-transformers` · `umap-learn` |

> ⚠️ **로컬 임베딩(e5)을 쓰려면 torch 가 필요하다** — 온톨로지 실험 대부분은 통제변수로 e5 를 쓴다.
> 그때 `uv pip install torch sentence-transformers` 로 추가하라(rag_project venv 는 이것 때문에 5.3G 다).
> `hipporag` 는 설치하지 마라 — torch 2.13→2.5.1 · transformers 5.14→4.45 로 강등시킨다.

`.env`(`GEMINI_API_KEY`·`HF_TOKEN`·`NVIDIA_API_KEY`)는 rag_project 에서 복사돼 있다. **커밋 금지.**

## 트랙 상태 — 🔒 종료됨 (2026-08-02)

**온톨로지는 추출·추론·검색·완전열거 네 지점에서 답변 정확도를 못 올렸다.** 사전등록 게이트 실패.
문헌은 정반대 결론(OG-RAG +40%)인데 **조건이 넷 다 달랐다** — 반드시 §12 를 먼저 읽어라.

| 읽을 것 | 무엇이 |
| --- | --- |
| [docs/ONTOLOGY.md](docs/ONTOLOGY.md) | 지침서. **§12 문헌 대조**·§6 게이트 판정·§10 함정 |
| [docs/ONTOLOGY_PHASE1.md](docs/ONTOLOGY_PHASE1.md) | 경량 T-Box 실측 |
| [docs/ONTOLOGY_PHASE2.md](docs/ONTOLOGY_PHASE2.md) | 형식 OWL·Neo4j·질의 벤치 |
| [docs/FINDINGS.md](docs/FINDINGS.md) §10.1·§10.4 | 추출 품질 실측 |

**재개 조건** — 넷 중 하나라도 성립할 때:

1. 목표가 「답변」에서 **「질의 가능한 KG」** 로 바뀔 때
2. **인과 도메인 실데이터**(MES/WMS)가 생길 때
3. 실제 조직 문서에서 **온톨로지를 요구하는 질의 유형**이 나타날 때
4. **LLM 이 모르는 전문 도메인 + 사람이 검수한 온톨로지**가 확보될 때 (§12.5 — 문헌 대조에서 추가)

> **★ 남은 미완 셋이 하나로 수렴한다** — 위 3·4 와 [CLAUDE.md](CLAUDE.md) §9-1「실제 조직 문서로
> 재검증」과 [RESULT.md](docs/RESULT.md) 커뮤니티 프로필 재개 조건이 **같은 조건**이다.
> **필요한 것은 코드가 아니라 진짜 문서 한 벌이다.**

## 작업 규칙

1. **온톨로지 작업은 `onto/track` 에서만.** RAG 본체 수정이 필요하면 `rag_project` 폴더에서 `main` 에.
2. **결정은 커밋 메시지에 남긴다** — 다른 폴더에서 `git log` 로 읽는다. 문서를 두 벌 관리하지 마라.
3. **문서를 양쪽에서 고치지 마라.** 같은 파일을 두 브랜치에서 편집하면 지난번 VALIDATION.md 꼴이 난다.
4. 병합은 **지시가 있을 때만.** 트랙이 끝났으므로 기본은 병합하지 않고 브랜치로 둔다.
