"""RAPTOR — 재귀 클러스터+요약 트리 (계층 계열). 원저자 알고리즘 충실 구현.

Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*
(arXiv 2401.18059). 원저자 레포(parthsarthi03/raptor)의 클러스터링을 그대로 따른다:
  · 차원축소 **UMAP** — global(n_neighbors=√N, cosine)→dim 10, 큰 클러스터는 local UMAP 재축소
  · 클러스터 수 **BIC**로 GMM(1..50) 최소 선택
  · **GMM soft** — predict_proba > 0.1 (한 노드가 여러 클러스터 소속 가능)
  · 클러스터 토큰 > 3500 이면 **local 재클러스터**(재귀)
  · 클러스터별 LLM 요약 → 부모 노드, 위로 반복 → 트리
  · 검색 = **collapsed** — 리프+전 요약 노드를 한 벡터풀에서 top-k (StandardRAG 와 동일 엔진)

★ 공정 비교 통제(§6.0·§10.10 와 동일 원칙): 임베딩=로컬 e5, 요약·생성 LLM=Gemini 로
  다른 기법과 **동일**. 검색 구조(RAPTOR 트리)만 변수. → 원논문(OpenAI 임베딩·GPT)과
  다른 유일한 지점은 임베딩·LLM 통제뿐이고, **알고리즘(UMAP+BIC-GMM+재귀+collapsed)은 100% 충실**.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from ..core.config import Config
from ..llms.factory import build_llm
from ._common import LlamaIndexBackend

# 원저자 레포 상수 (parthsarthi03/raptor)
_REDUCTION_DIM = 10          # UMAP 축소 차원
_GMM_THRESHOLD = 0.1         # soft 소속 확률 임계
_MAX_CLUSTERS = 50           # BIC 탐색 상한
_MAX_TOKENS_CLUSTER = 3500   # 이 토큰 초과 클러스터는 local 재클러스터
_LOCAL_NEIGHBORS = 10        # local UMAP n_neighbors
_MAX_LAYERS = 5              # 트리 최대 층
_RANDOM_STATE = 224          # 원저자 시드(재현성)


def _log(msg: str) -> None:
    """stderr 즉시 플러시 로그(파이프 뒤에서도 진행 보임)."""
    sys.stderr.write(f"\n[raptor] {msg}\n")
    sys.stderr.flush()


def _n_tokens(text: str) -> int:
    """tiktoken(cl100k) 토큰 수 — 원저자와 동일 기준(없으면 단어수 근사)."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return len(text.split())


def _truncate(text: str, max_tokens: int) -> str:
    """요약 입력을 max_tokens 로 자른다(과대 클러스터에서 출력 MAX_TOKENS 폭주 방지).

    RAPTOR 는 클러스터를 ≤3500 토큰으로 유지하는 게 설계 의도(재귀 게이트) → 여기서
    동일 상한을 강제. tiktoken 없으면 문자수 근사(1토큰≈4자).
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        toks = enc.encode(text)
        return text if len(toks) <= max_tokens else enc.decode(toks[:max_tokens])
    except Exception:
        return text[: max_tokens * 4]


def _umap(emb: np.ndarray, dim: int, n_neighbors: int) -> np.ndarray:
    """UMAP 차원축소(cosine, 시드 고정). n_neighbors 는 표본 수보다 작게 clamp."""
    import umap

    nn = max(2, min(n_neighbors, len(emb) - 1))
    return umap.UMAP(
        n_neighbors=nn, n_components=min(dim, len(emb) - 2), metric="cosine",
        random_state=_RANDOM_STATE,
    ).fit_transform(emb)


# reg_covar: 작은/붕괴 표본에서 공분산 특이화 방지(수치 안정화, 알고리즘 변경 아님).
_REG_COVAR = 1e-4


def _gmm(k: int, reduced: np.ndarray) -> Any:
    """수치 안정화(reg_covar) GMM 적합."""
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(
        n_components=k, random_state=_RANDOM_STATE, reg_covar=_REG_COVAR
    ).fit(reduced)


def _optimal_k(reduced: np.ndarray) -> int:
    """BIC 로 GMM 클러스터 수(1..min(50,N)) 중 최소 BIC 선택. 적합 실패 k 는 건너뜀."""
    max_k = min(_MAX_CLUSTERS, len(reduced))
    bics: list[float] = []
    for k in range(1, max_k + 1):
        try:
            bics.append(_gmm(k, reduced).bic(reduced))
        except Exception:
            break  # 표본 대비 k 과다로 적합 불가 → 여기까지가 유효 범위
    return int(np.argmin(bics)) + 1 if bics else 1


def _gmm_soft(reduced: np.ndarray) -> tuple[list[np.ndarray], int]:
    """GMM soft 클러스터 — 각 노드를 확률 > threshold 인 모든 클러스터에 배정.

    출력: (노드별 소속 클러스터 id 배열 리스트, 클러스터 수)
    """
    k = _optimal_k(reduced)
    gm = _gmm(k, reduced)
    probs = gm.predict_proba(reduced)
    labels = [np.where(p > _GMM_THRESHOLD)[0] for p in probs]
    # 임계 초과가 하나도 없는 노드는 최댓값 클러스터에 강제 배정(고아 방지)
    labels = [lab if lab.size else np.array([int(np.argmax(probs[i]))])
              for i, lab in enumerate(labels)]
    return labels, k


def _cluster(embeddings: np.ndarray, texts: list[str]) -> list[list[int]]:
    """원저자 perform_clustering — global 후 큰 클러스터만 local 재클러스터.

    입력: embeddings (N,D), texts (요약 토큰 게이트용)
    출력: 노드별 최종 클러스터 id 리스트(soft, list[list[int]])
    """
    n = len(embeddings)
    if n <= _REDUCTION_DIM + 1:
        return [[0] for _ in range(n)]  # 표본 적으면 단일 클러스터

    reduced = _umap(embeddings, _REDUCTION_DIM, int((n - 1) ** 0.5))
    global_labels, n_global = _gmm_soft(reduced)

    out: list[list[int]] = [[] for _ in range(n)]
    total = 0
    for gi in range(n_global):
        members = [j for j in range(n) if gi in global_labels[j]]
        if not members:
            continue
        tok = sum(_n_tokens(texts[j]) for j in members)
        # 토큰 많고 표본 충분하면 local 재클러스터, 아니면 통째 한 클러스터
        if tok > _MAX_TOKENS_CLUSTER and len(members) > _REDUCTION_DIM + 1:
            sub = embeddings[members]
            reduced_l = _umap(sub, _REDUCTION_DIM, _LOCAL_NEIGHBORS)
            local_labels, n_local = _gmm_soft(reduced_l)
        else:
            local_labels, n_local = [np.array([0]) for _ in members], 1
        for mi, j in enumerate(members):
            for lc in local_labels[mi]:
                out[j].append(int(lc) + total)
        total += n_local
    # 고아(어느 클러스터에도 못 든 노드) 방지
    for j in range(n):
        if not out[j]:
            out[j] = [total]
            total += 1
    return out


_SUMMARY_PROMPT = (
    "Write a summary of the following, including as many key details as possible:\n\n{ctx}\n\nSummary:"
)


class RAPTOR(LlamaIndexBackend):
    """RAPTOR — 재귀 요약 트리 인덱싱 + collapsed 검색. index()만 커스텀."""

    name = "raptor"

    def __init__(self, cfg: Config, llm: Any, embed_model: Any):
        """공통 초기화 + 요약 전용 LLM(max_tokens 8192) 준비.

        요약은 큰 클러스터 컨텍스트를 다루므로 생성용(4096)보다 넉넉한 상한이 필요하다
        (gemini-2.5-flash 는 MAX_TOKENS 도달 시 예외를 던져 인덱싱이 죽음 — CLAUDE.md §5.1).
        """
        super().__init__(cfg, llm, embed_model)
        self._summ_llm = build_llm(replace(cfg, llm=replace(cfg.llm, max_tokens=8192)))

    def _summarize(self, text: str) -> str:
        """클러스터 본문을 요약해 부모 노드 텍스트를 만든다(입력 3500토큰 캡)."""
        ctx = _truncate(text, _MAX_TOKENS_CLUSTER)
        return str(self._summ_llm.complete(_SUMMARY_PROMPT.format(ctx=ctx))).strip()

    def index(self, documents: Sequence[Any]) -> None:
        """리프 청킹 → 재귀(클러스터+요약) 트리 구축 → 전 노드로 VectorStoreIndex 영속화.

        입력: documents — 로드된 LlamaIndex Document 목록
        출력: 없음(리프+요약 노드를 담은 collapsed 인덱스를 persist_dir 에 저장)
        """
        from llama_index.core import Settings, VectorStoreIndex
        from llama_index.core.schema import TextNode

        leaves = Settings.node_parser.get_nodes_from_documents(list(documents))
        _log(f"리프 청크 {len(leaves)}개 임베딩")
        for n, e in zip(leaves, self.embed_model.get_text_embedding_batch(
            [x.get_content() for x in leaves], show_progress=False)):
            n.embedding = e

        all_nodes: list[Any] = list(leaves)
        current = leaves
        for layer in range(1, _MAX_LAYERS + 1):
            if len(current) <= _REDUCTION_DIM + 1:
                break
            emb = np.array([n.embedding for n in current])
            texts = [n.get_content() for n in current]
            clusters = _cluster(emb, texts)
            groups: dict[int, list[int]] = defaultdict(list)
            for i, cids in enumerate(clusters):
                for c in cids:
                    groups[c].append(i)
            _log(f"층 {layer}: {len(current)}노드 → {len(groups)}클러스터 요약")
            summaries: list[Any] = []
            for members in groups.values():
                ctx = "\n\n".join(texts[m] for m in members)
                node = TextNode(
                    text=self._summarize(ctx),
                    metadata={"raptor_layer": layer, "file_name": None},
                )
                node.embedding = self.embed_model.get_text_embedding(node.get_content())
                summaries.append(node)
            all_nodes.extend(summaries)
            current = summaries
            if len(groups) <= 1:  # 루트 도달
                break

        _log(f"전체 노드 {len(all_nodes)}개(리프+요약)로 collapsed 인덱스 구축")
        self._index = VectorStoreIndex(nodes=all_nodes)
        self._index.storage_context.persist(persist_dir=self.persist_dir)

    def _make_engine(self) -> Any:
        """collapsed 검색 — 리프+요약을 한 벡터풀에서 top-k(StandardRAG 와 동일)."""
        return self._index.as_query_engine(similarity_top_k=self.cfg.top_k)
