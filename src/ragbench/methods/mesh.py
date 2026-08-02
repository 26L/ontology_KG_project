"""MeSH 온톨로지 검색 — 사람이 큐레이션한 계층으로 문서를 찾는다 (BioASQ 온톨로지 축).

왜 이 팔인가: 지금까지의 평가셋은 **온톨로지 능력을 요구하는 문항이 하나도 없었다**
(전부 "문단 찾아 → 답 읽기"). BioASQ 의 `list` 유형은 "…를 **모두** 나열하라"는
완전열거형이고, 정답 엔티티가 문서 20여 개에 흩어져 있다 — 완전성이 곧 점수다.
**계층을 알면 빠짐없이 모을 수 있는가**를 여기서 처음 잰다.

왜 MeSH 인가(§DESIGN 온톨로지 축 선정):
  · **우리가 추출하지 않는다** — PubMed 이 문서마다 사람이 붙인 표제어를 준다.
    추출 오류가 실험을 오염시키지 않는다(우리 KG 추출은 F1 0.19 수준이었다).
  · **계층이 문자열에 들어 있다** — 트리번호 `C04.588.274.761` 의 prefix 가 곧 상위 개념.
    `C04`(신생물) ⊃ `C04.588` ⊃ `C04.588.274` ⊃ … → subsumption 이 prefix 비교로 끝나
    추론기(rdflib/owlrl)가 필요 없다.

설계 — 대조군과 처리군의 **변수는 subsumption 하나**:
  MeshExactRAG      질의 표제어와 **정확히 같은** 표제어를 가진 문서
  MeshSubsumeRAG    + 그 표제어의 **하위 개념**을 가진 문서까지 (cfg.mesh.subsumption)
둘 다 벡터 검색과 RRF 로 융합한다 — §10.5 에서 "단일 검색 기법"이 그래프를 죽였던
전례가 있어, 온톨로지 검색만 단독으로 쓰지 않는다.

질의→표제어 매칭은 **결정론적**이다(LLM 0): 표제어 이름이 질문에 문자열로 나타나면 채택.
단 `Humans`(문서 78%)처럼 흔한 표제어는 변별력이 없어 df_max 로 잘라낸다.
"""
from __future__ import annotations

import json
import re
from typing import Any

from llama_index.core.schema import NodeWithScore, QueryBundle

from ._common import LlamaIndexBackend, ko_tokenize


def _norm(s: str) -> str:
    """소문자 + 영숫자만 남긴 공백 구분 문자열(부분어 오탐을 줄이려 양끝에 공백을 둔다)."""
    return " " + re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip() + " "


class _MeshRetriever:
    """MeSH 표제어(+선택적 하위 개념)로 문서를 찾는 검색기.

    입력: nodes — 코퍼스 노드 / sidecar — {파일명: [{ui,name}…]} / tree — {UI: {name,tree}}
          subsumption — 하향 확장 여부(이 팔의 유일한 변수) / df_max — 흔한 표제어 컷
    """

    def __init__(self, nodes, sidecar: dict, tree: dict, top_k: int,
                 subsumption: bool, df_max: float) -> None:
        self.top_k = top_k
        self.subsumption = subsumption
        self._by_file: dict[str, list] = {}
        for n in nodes:
            fn = (n.metadata or {}).get("file_name")
            if fn:
                self._by_file.setdefault(fn, []).append(n)

        ndoc = max(len(self._by_file), 1)
        df: dict[str, int] = {}
        for fn in self._by_file:
            for m in sidecar.get(fn, []):
                if m.get("ui"):
                    df[m["ui"]] = df.get(m["ui"], 0) + 1
        # 흔한 표제어는 질의 매칭에서 뺀다(Humans 는 문서 78%에 붙어 있어 전 문서를 끌어온다)
        self._common = {u for u, c in df.items() if c / ndoc > df_max}

        self._tree = tree
        self._doc_ui: dict[str, set[str]] = {
            fn: {m["ui"] for m in sidecar.get(fn, []) if m.get("ui")} for fn in self._by_file
        }
        # 문서가 가진 트리번호(하향 확장 시 조상 매칭에 쓴다)
        self._doc_tn: dict[str, set[str]] = {
            fn: {t for u in uis for t in tree.get(u, {}).get("tree", [])}
            for fn, uis in self._doc_ui.items()
        }
        # 질의 매칭용 {정규화 표제어 이름: UI} — 짧은 이름은 오탐이 많아 제외
        self._name2ui = {
            _norm(v["name"]): u for u, v in tree.items()
            if u not in self._common and len(v.get("name", "")) >= 5
        }

    def query_uis(self, question: str) -> list[str]:
        """질문에 문자열로 등장하는 MeSH 표제어(UI). 결정론적, LLM 0."""
        q = _norm(question)
        return [u for name, u in self._name2ui.items() if name in q]

    def retrieve(self, question: str) -> list[NodeWithScore]:
        uis = self.query_uis(question)
        if not uis:
            return []
        want_ui = set(uis)
        want_tn = {t for u in uis for t in self._tree.get(u, {}).get("tree", [])}

        # ★ subsumption 은 **구성상 엄격한 상위집합**이어야 한다 — 정확일치가 찾은 것을
        # 하나도 밀어내지 않고, 놓친 문서만 뒤에 덧붙인다. 설계 단계 실측이 두 번 고쳐줬다:
        #   ① 두 매칭을 한 척도로 섞음 → gold 적중 7.22→6.28 하락(약한 하위매칭이 강한 정확일치를 밀어냄)
        #   ② 하위매칭을 동점 타이브레이커로 씀 → 여전히 6문항에서 gold 가 top_k 밖으로 밀림
        # → 정확일치 그룹의 순서를 그대로 두고, 하위전용 그룹을 **뒤에** 붙인다.
        exact_g: list[tuple[int, str]] = []
        desc_g: list[tuple[int, str]] = []
        for fn in self._by_file:
            exact = len(want_ui & self._doc_ui[fn])
            if exact:
                exact_g.append((exact, fn))
                continue
            if self.subsumption:
                # 하위 개념: 문서 트리번호가 질의 트리번호로 시작하면 그 하위다
                desc = sum(1 for dt in self._doc_tn[fn]
                           if any(dt.startswith(wt + ".") for wt in want_tn))
                if desc:
                    desc_g.append((desc, fn))
        exact_g.sort(reverse=True)
        desc_g.sort(reverse=True)
        scored = exact_g + desc_g

        out: list[NodeWithScore] = []
        for hit, fn in scored:
            for n in self._by_file[fn]:
                out.append(NodeWithScore(node=n, score=float(hit)))
                if len(out) >= self.top_k:
                    return out
        return out


class MeshRAG(LlamaIndexBackend):
    """벡터 검색 + MeSH 온톨로지 검색을 RRF 로 융합하는 백엔드(기본: subsumption 켬)."""

    name = "mesh"
    subsumption: bool | None = None   # None 이면 cfg 를 따른다

    def _mesh_data(self) -> tuple[dict, dict]:
        mc = self.cfg.mesh
        if not mc.sidecar or not mc.tree:
            raise ValueError("mesh.sidecar / mesh.tree 설정이 필요합니다 "
                             "(scripts/build_bioasq_bench.py · build_mesh_tree.py 산출물)")
        return (json.load(open(mc.sidecar, encoding="utf-8")),
                json.load(open(mc.tree, encoding="utf-8")))

    def _make_engine(self) -> Any:
        """벡터 검색기와 MeSH 검색기를 RRF 로 융합한 질의 엔진."""
        from llama_index.core.query_engine import RetrieverQueryEngine
        from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever

        sidecar, tree = self._mesh_data()
        nodes = self._nodes()
        use_sub = self.cfg.mesh.subsumption if self.subsumption is None else self.subsumption
        core = _MeshRetriever(nodes, sidecar, tree, self.cfg.top_k,
                              use_sub, self.cfg.mesh.df_max)

        class _Adapter(BaseRetriever):
            def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                return core.retrieve(query_bundle.query_str)

        vector = self._index.as_retriever(similarity_top_k=self.cfg.top_k)
        fusion = QueryFusionRetriever(
            [vector, _Adapter()],
            similarity_top_k=self.cfg.top_k,
            num_queries=1,             # LLM 질의 확장 끔 — 다른 팔과 동일 조건
            mode="reciprocal_rerank",  # RRF (hybrid 와 같은 융합 방식)
            use_async=False,
            llm=self.llm,
        )
        return RetrieverQueryEngine.from_args(fusion, llm=self.llm)


class MeshExactRAG(MeshRAG):
    """대조군 — MeSH 표제어 **정확일치**만. 처리군과의 차이는 subsumption 하나뿐이다."""

    name = "mesh_exact"
    subsumption = False


class MeshSubsumeRAG(MeshRAG):
    """처리군 — 표제어의 **하위 개념**까지 확장(트리번호 prefix)."""

    name = "mesh_subsume"
    subsumption = True
