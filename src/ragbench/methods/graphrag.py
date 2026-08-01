"""GraphRAG 계열 — LLM로 엔티티·관계를 추출해 속성 그래프를 만들고 그래프 검색으로 답변.

추출기만 다른 3종을 비교 대상으로 둔다(같은 인터페이스):
- graphrag         : SimpleLLMPathExtractor — 평면 트리플(타입·속성 없음). 기준선.
- graphrag_schema  : SchemaLLMPathExtractor — 도메인 스키마 강제(closed-world) + 속성(description).
- graphrag_dynamic : DynamicLLMPathExtractor — 시드 온톨로지(open-world) + 속성(description).

주의: 인덱싱 시 청크마다 LLM 추출 → 시간 소요. 임베딩은 로컬 권장(rate limit 회피).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Any, Sequence

from ._common import LlamaIndexBackend
from ..llms.factory import build_llm

# 도메인 온톨로지 (하울 코퍼스) — Schema/Dynamic 공통 시드
ENTITY_TYPES = ["직원", "부서", "프로젝트", "규정", "양식", "장비", "회의", "법령", "직급"]
RELATION_TYPES = ["소속", "참여", "사용", "담당", "보고", "인용", "근거", "승인"]


class GraphRAG(LlamaIndexBackend):
    """기준선 — SimpleLLMPathExtractor(평면 트리플)."""

    name = "graphrag"
    _big = None

    def _big_llm(self) -> Any:
        """max_tokens=8192 로 키운 LLM을 만들어 캐시한다(추출·답변 합성 공용).

        출력: LlamaIndex LLM 객체(인스턴스 단위로 1회만 생성)
        """
        # 추출·합성 모두 출력이 길어 max_tokens 여유 필요(2.5 thinking 토큰).
        if self._big is None:
            big = dataclasses.replace(
                self.cfg, llm=dataclasses.replace(self.cfg.llm, max_tokens=8192)
            )
            self._big = build_llm(big)
        return self._big

    def _extractor(self) -> Any:
        """청크당 최대 8개의 평면 트리플을 뽑는 추출기를 만든다(타입·속성 없음).

        출력: SimpleLLMPathExtractor
        """
        from llama_index.core.indices.property_graph import SimpleLLMPathExtractor

        return SimpleLLMPathExtractor(
            llm=self._big_llm(), max_paths_per_chunk=8, num_workers=2
        )

    def index(self, documents: Sequence[Any]) -> None:
        """문서에서 속성 그래프를 구축해 persist_dir 에 저장한다.

        입력: documents — 로더가 읽어온 LlamaIndex Document 목록
        출력: 없음(청크마다 LLM 추출 → PropertyGraphIndex 생성 후 디스크에 영속화)
        """
        from llama_index.core import PropertyGraphIndex

        self._index = PropertyGraphIndex.from_documents(
            list(documents),
            llm=self.llm,
            embed_model=self.embed_model,
            kg_extractors=[self._extractor()],
            embed_kg_nodes=True,
            show_progress=True,
        )
        self._index.storage_context.persist(persist_dir=self.persist_dir)

    def _ensure_loaded(self) -> None:
        """저장된 그래프 인덱스를 아직 안 읽었으면 디스크에서 읽어 온다.

        출력: 없음(self._index 채움. 인덱스 폴더가 없으면 FileNotFoundError)
        """
        if self._index is not None:
            return
        if not os.path.isdir(self.persist_dir):
            raise FileNotFoundError(
                f"인덱스가 없습니다: {self.persist_dir}. 먼저 'ragbench index --method {self.name}' 를 실행하세요."
            )
        from llama_index.core import StorageContext, load_index_from_storage

        sc = StorageContext.from_defaults(persist_dir=self.persist_dir)
        self._index = load_index_from_storage(sc)

    def _make_engine(self) -> Any:
        """그래프 검색 기반 질의 엔진을 만든다(재순위·융합 없는 기준선).

        출력: LlamaIndex query engine (top_k = cfg.top_k)
        """
        import nest_asyncio  # 그래프 검색기의 중첩 async 허용

        nest_asyncio.apply()
        return self._index.as_query_engine(
            similarity_top_k=self.cfg.top_k, llm=self._big_llm()
        )


class GraphRAGSchema(GraphRAG):
    """도메인 스키마 강제 추출(closed-world) + 엔티티/관계 description."""

    name = "graphrag_schema"

    def _extractor(self) -> Any:
        """ENTITY_TYPES·RELATION_TYPES 만 허용하는 closed-world 추출기를 만든다.

        `cfg.tbox_path` 가 있으면 **그 T-Box(클래스·관계·도메인/레인지)로 대체**한다 —
        도메인이 다른 코퍼스(DocRED 등)에 사내 스키마를 그대로 씌우면 검증이 무의미해진다.
        이때 kg_validation_schema 도 T-Box 의 실제 도메인 제약으로 채운다(기존 전조합 허용과 대비).

        출력: SchemaLLMPathExtractor (타입 제약만, props 는 Gemini 제약으로 미사용)
        """
        import json
        import os
        from typing import Literal

        from llama_index.core.indices.property_graph import SchemaLLMPathExtractor

        ents, rels = list(ENTITY_TYPES), list(RELATION_TYPES)
        validation = {e: rels for e in ents}  # 기본: 전조합 허용(도메인/레인지 미강제)
        tbox_path = getattr(self.cfg, "tbox_path", None)
        if tbox_path and os.path.exists(tbox_path):
            tbox = json.load(open(tbox_path, encoding="utf-8"))
            ents = list(tbox["classes"])
            rels = list(tbox["relations"])
            # 도메인 제약: 이 클래스에서 출발할 수 있는 관계만 허용
            validation = {e: sorted({r for pair, rs in tbox["allowed_by_pair"].items()
                                     if pair.split("|")[0] == e for r in rs}) or rels
                          for e in ents}
        ent = Literal[tuple(ents)]
        rel = Literal[tuple(rels)]
        # 주의: props(description) 지정 시 JSON 스키마에 additionalProperties 발생 →
        # Gemini Developer API가 거부(Vertex만 지원) → props 없이 type 제약만 사용.
        return SchemaLLMPathExtractor(
            llm=self._big_llm(),
            possible_entities=ent,
            possible_relations=rel,
            kg_validation_schema=validation,
            strict=False,
            # 청크당 트리플 상한. 기본 8은 gold 밀도(문서당 ~36관계)에 크게 못 미쳐
            # "타입 스키마의 효과"가 아니라 "상한"을 재게 된다 → 설정으로 뺀다.
            max_triplets_per_chunk=getattr(self.cfg, "max_triplets_per_chunk", 8),
            num_workers=2,
        )


class GraphRAGDynamic(GraphRAG):
    """시드 온톨로지 기반 동적 추출(open-world) + 엔티티/관계 description."""

    name = "graphrag_dynamic"

    def _extractor(self) -> Any:
        """도메인 타입을 시드로만 주고 새 타입도 허용하는 open-world 추출기를 만든다.

        출력: DynamicLLMPathExtractor (엔티티·관계에 description 속성 포함)
        """
        from llama_index.core.indices.property_graph import DynamicLLMPathExtractor

        return DynamicLLMPathExtractor(
            llm=self._big_llm(),
            allowed_entity_types=ENTITY_TYPES,
            allowed_relation_types=RELATION_TYPES,
            allowed_entity_props=["description"],
            allowed_relation_props=["description"],
            max_triplets_per_chunk=8,
            num_workers=2,
        )
