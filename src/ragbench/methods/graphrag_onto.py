"""graphrag_onto — T-Box(경량 온톨로지) 강제 추출 그래프.

왜 이 설계인가 — 진단(scripts/diagnose_edge_gap.py)이 처방을 정했다:
  · 라벨 정확 recall **0.003** — 연결된 쌍조차 자유 서술형 라벨(1,865종: "located in",
    "is a" …)이라 gold Wikidata P-ID 와 맞을 수가 없다 → **허용 P-ID 로 제약**해야 한다.
  · D1 엔티티 미포착 38.4%(그 중 62%가 LOC) · D3 관계 미추출 29.3% — 합쳐 67.7% 가
    **망라성(exhaustiveness)** 문제다. 타입 어휘만 바꿔선 안 고쳐진다 → **망라 지시 + 후보쌍
    열거형 분류**로 간다. (NUM 은 recall 0.078 로 최악이지만 gold 관계 참여가 3.2% 뿐이라
    우선순위가 낮다 — 추측 대신 측정으로 판단.)
  · 청크 분리는 원인이 아니다(문서당 1청크, 실측) → 청킹은 건드리지 않는다.

그래서 추출을 2패스로 나눈다:
  Pass A  망라적 엔티티 추출 — 타입 풀을 gold 와 **같은** DocRED 6클래스로 정렬
  Pass B  T-Box 제약 관계 분류 — 문서에 실재하는 타입쌍이 허용하는 P-ID 후보만 제시하고
          그 중에서 고르게 한다(자유 생성 금지). 후보 공간이 96 → 타입쌍당 중앙 12 로 준다.
  후처리  도메인/레인지 위반 트리플 폐기(적합성 검증 = 온톨로지 선행 2). 폐기율을 로그로 남긴다.

검색층은 GraphRAGE2B 그대로 상속한다 — 게이트 비교에서 **변수를 추출 스키마 하나로** 묶기 위함.

전제: config/docred_tbox.json (scripts/build_docred_tbox.py 로 train split 에서 유도).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from .graphrag_e2b import (
    GraphRAGE2B,
    _EXTRACT_RETRIES,
    _EXTRACT_TIMEOUT_S,
    _ExtractCache,
    _log,
    _cache_key,
    normalize_name,
    normalize_rel,
    normalize_type,
)

# gold(DocRED) 와 동일한 클래스 체계 — 채점 정합성을 위해 임의로 늘리지 않는다.
CLASSES = ("PER", "ORG", "LOC", "TIME", "NUM", "MISC")
_CLASS_ALIAS = {
    "PERSON": "PER", "PEOPLE": "PER", "HUMAN": "PER",
    "ORGANIZATION": "ORG", "ORGANISATION": "ORG", "COMPANY": "ORG", "GROUP": "ORG",
    "LOCATION": "LOC", "PLACE": "LOC", "GPE": "LOC", "COUNTRY": "LOC", "CITY": "LOC",
    "DATE": "TIME", "YEAR": "TIME", "TIMES": "TIME",
    "NUMBER": "NUM", "QUANTITY": "NUM", "CARDINAL": "NUM",
    "WORK": "MISC", "EVENT": "MISC", "CONCEPT": "MISC", "PRODUCT": "MISC",
    "LANGUAGE": "MISC", "NATIONALITY": "MISC", "OTHER": "MISC",
}

PROMPT_ENTITY = (
    "Extract EVERY entity mention from the document below. Be exhaustive: include every "
    "named person, organization, location, date, number and other named thing, even if it "
    "is mentioned only once or seems minor. Do not summarize and do not skip any.\n\n"
    "Output ONLY lines in this exact format, no other text:\n"
    "[엔티티]\n"
    "name | TYPE | one-line description\n\n"
    "TYPE must be exactly one of:\n"
    "  PER  — a person\n"
    "  ORG  — organization, company, band, team, institution, government body\n"
    "  LOC  — country, city, state, region, or any geographic place\n"
    "  TIME — date, year, month, or time period\n"
    "  NUM  — number, count, quantity, or measurement\n"
    "  MISC — any other named thing (work of art, event, nationality, language, product)\n\n"
    "문서:\n{text}\n"
)

# 애블레이션 — PROMPT_ENTITY 에서 **망라 지시만** 뺀 것(타입 풀 정렬은 유지).
# onto 의 엔티티 이득(2pass 0.772 → onto 0.894)이 ②타입 정렬 때문인지 ③망라 지시 때문인지
# 갈라야 한다. 이 프롬프트로 재추출하면 2pass → noexh → onto 계단으로 두 요인이 분리된다.
PROMPT_ENTITY_TYPED = (
    "Extract the key entities from the document below.\n\n"
    "Output ONLY lines in this exact format, no other text:\n"
    "[엔티티]\n"
    "name | TYPE | one-line description\n\n"
    "TYPE must be exactly one of:\n"
    "  PER  — a person\n"
    "  ORG  — organization, company, band, team, institution, government body\n"
    "  LOC  — country, city, state, region, or any geographic place\n"
    "  TIME — date, year, month, or time period\n"
    "  NUM  — number, count, quantity, or measurement\n"
    "  MISC — any other named thing (work of art, event, nationality, language, product)\n\n"
    "문서:\n{text}\n"
)

PROMPT_RELATION = (
    "Below is a document and the entities found in it. State the relations that the document "
    "EXPLICITLY supports between these entities.\n\n"
    "Rules:\n"
    "- Use ONLY relation IDs from the allowed list. Never invent a relation or use plain words.\n"
    "- Only state a relation if the document supports it. Do not guess.\n"
    "- Be exhaustive: state every supported relation, including ones between minor entities.\n"
    "- Use entity names exactly as written in the entity list.\n\n"
    "Allowed relations (ID — meaning):\n{allowed}\n\n"
    "Entities:\n{entities}\n\n"
    "Output ONLY lines in this exact format, no other text:\n"
    "[관계]\n"
    "source_entity | RELATION_ID | target_entity\n\n"
    "문서:\n{text}\n"
)

# ── 애블레이션(대조군) 프롬프트 ──────────────────────────────────────────
# graphrag_onto 는 e2b 대비 4가지를 동시에 바꾼다: ①1패스→2패스(LLM 호출 2배) ②타입 풀 정렬
# ③망라 지시 ④폐쇄 라벨+T-Box. 그래서 "온톨로지 덕분"인지 "계산량 2배 덕분"인지 갈리지 않는다.
# 이 대조군은 **①만** 적용한다 — 자유 타입 풀·자유 라벨·e2b 정규화·끝점 노드 생성·T-Box 미적용.
# 따라서 e2b→2pass 델타 = 호출 2배 효과, 2pass→onto 델타 = 온톨로지 패키지 효과.
PROMPT_ENTITY_FREE = (
    "Extract the key entities from the document below. "
    "Output ONLY in the exact format below, with no other explanatory text.\n\n"
    "name | type | one-line description\n"
    "(type is one of: person/place/organization/work/event/group/date/concept)\n\n"
    "문서:\n{text}\n"
)

PROMPT_RELATION_FREE = (
    "Below is a document and the entities found in it. Extract the relations between them. "
    "Output ONLY in the exact format below, with no other explanatory text.\n\n"
    "source_entity | relation | target_entity\n\n"
    "Entities:\n{entities}\n\n"
    "문서:\n{text}\n"
)

_CACHE = _ExtractCache()  # graphrag_e2b 의 싱글턴과 분리 — 캐시 파일이 섞이지 않게
_STATS = {"kept": 0, "dropped": 0, "flipped": 0}  # 적합성 검증 통계 — 제약이 얼마나 자르고 고치나


def parse_lines(resp: str, want: int) -> list[tuple[str, ...]]:
    """`a | b | c` 형식 줄만 뽑는다 — 섹션 마커에 의존하지 않는다.

    왜 전용 파서인가: graphrag_e2b 의 parse_extraction 은 `[엔티티]`/`[관계]` 마커로 상태를
    바꾸는데, 모델은 마커 없이 트리플만 뱉는 일이 잦다(실측: 20문서 중 19문서에서 관계 0건).
    여기선 패스마다 호출이 따로라 섹션 구분이 애초에 필요 없다.

    입력: resp — LLM 원문 / want — 필요한 칸 수(엔티티 3, 관계 3)
    출력: 앞 want 칸이 전부 비지 않은 튜플 목록. 형식 안내를 되받아친 줄은 걸러낸다.
    """
    out: list[tuple[str, ...]] = []
    for raw in resp.splitlines():
        s = raw.strip().lstrip("*-•·>").strip()
        if "|" not in s:
            continue
        parts = [p.strip() for p in s.split("|")]
        if len(parts) < want or not all(parts[:want]):
            continue
        if any(p in ("name", "TYPE", "source_entity", "target_entity", "RELATION_ID")
               for p in parts[:want]):
            continue  # 프롬프트의 형식 예시를 그대로 받아친 줄
        out.append(tuple(parts[:want]))
    return out


def normalize_class(typ: str) -> str:
    """LLM 이 붙인 타입 → DocRED 6클래스. 모르는 값은 MISC 로 접는다.

    입력: typ — 추출된 타입 문자열
    출력: CLASSES 중 하나
    """
    t = re.sub(r"[^A-Za-z]", "", (typ or "")).upper()
    if t in CLASSES:
        return t
    return _CLASS_ALIAS.get(t, "MISC")


class TBox:
    """경량 온톨로지 — 클래스·관계·도메인/레인지 허용쌍(scripts/build_docred_tbox.py 산출).

    쓰임 둘: ① Pass B 프롬프트의 후보 관계 가지치기 ② 후처리 적합성 검증(위반 트리플 폐기).
    """

    def __init__(self, path: str, subsum_path: str | None = None) -> None:
        """T-Box JSON 을 읽어 조회 인덱스를 만든다.

        입력: path — docred_tbox.json / subsum_path — subsumption 닫힘 JSON(선택)
        출력: 없음(self.allowed/label/name2pid/subsum 구성)
        """
        data = json.load(open(path, encoding="utf-8"))
        self.allowed: dict[str, list[str]] = data["allowed_by_pair"]
        self.label: dict[str, str] = {r: v["label"] for r, v in data["relations"].items()}
        # LLM 이 P-ID 대신 라벨명을 뱉는 경우를 되돌리기 위한 역인덱스
        self.name2pid = {v.lower(): r for r, v in self.label.items()}
        # 형식 온톨로지(Wikidata rdfs:subPropertyOf 폐포) — 적합성 검증에 추론을 쓴다
        self.subsum: dict[str, set[str]] = {}
        if subsum_path and os.path.exists(subsum_path):
            self.subsum = {k: set(v) for k, v in
                           json.load(open(subsum_path, encoding="utf-8")).items()}

    def candidates(self, types: set[str]) -> list[str]:
        """문서에 실재하는 타입들이 만들 수 있는 관계 후보(빈도순 합집합).

        입력: types — 이 문서에서 관측된 클래스 집합
        출력: P-ID 리스트. 타입쌍이 허용하지 않는 관계는 애초에 제시하지 않는다.
        """
        out: list[str] = []
        for a in types:
            for b in types:
                for r in self.allowed.get(f"{a}|{b}", []):
                    if r not in out:
                        out.append(r)
        return out

    def conforms(self, ht: str, pid: str, tt: str) -> bool:
        """트리플이 도메인/레인지를 지키는지 — 적합성 검증(온톨로지 선행 2).

        subsumption 닫힘이 있으면 **추론을 적용**한다: 예측 관계가 그 타입쌍에 직접
        허용돼 있지 않아도 **상위 속성이 허용돼 있으면 적합**으로 본다(P131 ⊑ P276 이고
        P276 이 LOC|LOC 에 허용되면 P131 도 허용). 이게 형식 온톨로지가 파이프라인에서
        실제로 하는 일이다 — 채점 완화가 아니라 **제약 판정에 추론을 쓰는 것**.
        """
        ok = self.allowed.get(f"{ht}|{tt}", ())
        if pid in ok:
            return True
        return bool(self.subsum.get(pid, set()) & set(ok))

    def to_pid(self, label: str) -> str | None:
        """추출된 관계 표기를 P-ID 로 정규화한다(P-ID 그대로거나 라벨명이거나).

        입력: label — 추출된 관계 문자열
        출력: P-ID. 어느 쪽으로도 해석 안 되면 None(폐기 대상)
        """
        s = (label or "").strip()
        m = re.search(r"\bP\d+\b", s, re.I)
        if m and m.group(0).upper() in self.label:
            return m.group(0).upper()
        return self.name2pid.get(s.lower())


def _build_onto_extractor_cls():
    """런타임에 TransformComponent 서브클래스를 만든다(상위 import 순서 의존 회피).

    출력: OntoExtractor 클래스
    """
    from llama_index.core.async_utils import run_jobs
    from llama_index.core.graph_stores.types import (
        EntityNode,
        Relation,
        KG_NODES_KEY,
        KG_RELATIONS_KEY,
    )
    from llama_index.core.llms.llm import LLM
    from llama_index.core.schema import BaseNode, MetadataMode, TransformComponent

    class OntoExtractor(TransformComponent):
        """2패스(망라 엔티티 → T-Box 제약 관계) 추출 + 적합성 검증 후처리."""

        llm: LLM
        tbox_path: str
        subsum_path: str = ""   # subsumption 닫힘 JSON — 주면 적합성 검증에 추론 적용
        num_workers: int = 1
        cache_path: str | None = None
        repair: bool = False     # 위반 트리플을 역방향이 적합하면 뒤집어 살린다(애블레이션)
        ontology: bool = True    # False = 대조군(2패스만 적용, 온톨로지 제약 없음)
        exhaustive: bool = True  # False = 망라 지시만 제거(타입 정렬은 유지) — 요인 분리용

        @classmethod
        def class_name(cls) -> str:
            """LlamaIndex 직렬화용 클래스 이름."""
            return "OntoPathExtractor"

        def __call__(self, nodes, show_progress: bool = False, **kwargs):
            """동기 진입점 — 비동기 추출을 이벤트 루프에서 돌린다."""
            return asyncio.run(self.acall(nodes, show_progress=show_progress, **kwargs))

        @property
        def _tbox(self) -> TBox:
            """T-Box 를 캐시한다(pydantic 필드가 아니라 클래스 속성에 보관).

            **경로별로 캐시한다** — 한 프로세스에서 tbox/subsum 이 다른 설정을 연달아 쓰면
            (예: docred_onto.yaml → docred_onto_owl.yaml) 단일 캐시는 앞의 T-Box 를 재사용해
            추론 적용 여부가 조용히 뒤바뀐다.
            """
            key = (self.tbox_path, getattr(self, "subsum_path", "") or "")
            cache = getattr(type(self), "_tbox_cache", None)
            if cache is None:
                cache = {}
                type(self)._tbox_cache = cache
            if key not in cache:
                cache[key] = TBox(key[0], key[1] or None)
            return cache[key]

        async def _ask(self, prompt: str) -> str:
            """LLM 호출을 타임아웃·재시도로 감싼다(한 청크가 전체를 멈추지 못하게).

            입력: prompt — 완성된 프롬프트
            출력: 응답 문자열. 전부 실패하면 빈 문자열
            """
            for attempt in range(_EXTRACT_RETRIES):
                try:
                    resp = await asyncio.wait_for(
                        self.llm.acomplete(prompt), timeout=_EXTRACT_TIMEOUT_S
                    )
                    return str(resp)
                except asyncio.TimeoutError:
                    _log(f"타임아웃({_EXTRACT_TIMEOUT_S:.0f}s) 재시도 {attempt + 1}/{_EXTRACT_RETRIES}")
                except Exception as exc:  # 502/503 등 공급자 일시장애
                    _log(f"추출 실패({type(exc).__name__}) 재시도 {attempt + 1}/{_EXTRACT_RETRIES}")
                if attempt < _EXTRACT_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
            return ""

        async def _extract(self, text: str) -> tuple[list, list]:
            """2패스 추출 — 엔티티(망라) → 관계(T-Box 제약).

            입력: text — 청크 본문
            출력: (엔티티[(이름,클래스,설명)], 관계[(출발,P-ID,도착)])
            """
            if not self.ontology:
                p_ent = PROMPT_ENTITY_FREE
            else:
                p_ent = PROMPT_ENTITY if self.exhaustive else PROMPT_ENTITY_TYPED
            ents_raw = parse_lines(await self._ask(p_ent.format(text=text)), 3)
            ents = []
            seen = set()
            for name0, typ, desc in ents_raw:
                name = normalize_name(name0)
                if not name or name.lower() in seen:
                    continue
                seen.add(name.lower())
                # 대조군은 타입도 손대지 않는다(정규화는 그래프 구축 단계에서 e2b 규칙으로)
                ents.append((name, normalize_class(typ) if self.ontology else typ, desc))
            if not ents:
                return [], []

            if not self.ontology:
                ent_txt = "\n".join(f"  {n}" for n, _, _ in ents)
                return ents, parse_lines(
                    await self._ask(PROMPT_RELATION_FREE.format(entities=ent_txt, text=text)), 3)

            # 이 문서에 실재하는 타입쌍이 허용하는 관계만 후보로 제시 → 후보 공간 가지치기
            box = self._tbox
            cand = box.candidates({t for _, t, _ in ents})
            if not cand:
                return ents, []
            allowed_txt = "\n".join(f"  {r} — {box.label.get(r, r)}" for r in cand)
            ent_txt = "\n".join(f"  {n} [{t}]" for n, t, _ in ents)
            rels_raw = parse_lines(
                await self._ask(PROMPT_RELATION.format(
                    allowed=allowed_txt, entities=ent_txt, text=text)), 3
            )
            return ents, rels_raw

        async def _aextract(self, node: BaseNode) -> BaseNode:
            """청크 하나를 2패스 추출하고 적합성 검증까지 마쳐 메타데이터에 심는다.

            입력: node — 텍스트 청크 노드
            출력: 같은 노드(KG_NODES_KEY/KG_RELATIONS_KEY 채움). 도메인/레인지를 어기거나
              P-ID 로 해석 안 되는 트리플은 폐기하고, 그 수를 캐시 통계에 누적한다.
            """
            text = node.get_content(metadata_mode=MetadataMode.LLM)[:4000]
            key = _cache_key(text)
            hit = _CACHE.get(key)
            if hit is not None:
                ents, rels = hit
            else:
                ents, rels = await self._extract(text)
                _CACHE.put(key, ents, rels)
            _CACHE.tick()

            kg_nodes = node.metadata.pop(KG_NODES_KEY, [])
            kg_rels = node.metadata.pop(KG_RELATIONS_KEY, [])
            meta = node.metadata.copy()

            name2node, name2type = {}, {}
            for name, cls, desc in ents:
                label = cls if self.ontology else normalize_type(name, cls)
                en = EntityNode(name=name, label=label,
                                properties={**meta, "description": desc})
                name2node[name.lower()] = en
                name2type[name.lower()] = label
                kg_nodes.append(en)

            if not self.ontology:
                # 대조군 — e2b 와 동일 처리: 관계 라벨은 표면형 정규화, 끝점이 없으면 노드를 만든다.
                for src0, rel0, tgt0 in rels:
                    src, tgt = normalize_name(src0), normalize_name(tgt0)
                    if not src or not tgt:
                        continue
                    for nm in (src, tgt):
                        if nm.lower() not in name2node:
                            n2 = EntityNode(name=nm, label=normalize_type(nm, ""), properties=meta)
                            name2node[nm.lower()] = n2
                            kg_nodes.append(n2)
                    kg_rels.append(Relation(
                        label=normalize_rel(rel0), source_id=name2node[src.lower()].id,
                        target_id=name2node[tgt.lower()].id, properties=meta))
                node.metadata[KG_NODES_KEY] = kg_nodes
                node.metadata[KG_RELATIONS_KEY] = kg_rels
                return node

            box = self._tbox

            kept = dropped = 0
            for src0, lab0, tgt0 in rels:
                src, tgt = normalize_name(src0), normalize_name(tgt0)
                pid = box.to_pid(lab0)
                if not src or not tgt or src.lower() == tgt.lower() or pid is None:
                    dropped += 1
                    continue
                sn, tn = name2node.get(src.lower()), name2node.get(tgt.lower())
                if sn is None or tn is None:
                    # 엔티티 목록에 없는 끝점 — 타입을 모르면 적합성 검증이 불가하니 버린다.
                    dropped += 1
                    continue
                st, tt = name2type[src.lower()], name2type[tgt.lower()]
                if not box.conforms(st, pid, tt):
                    # 역방향이 적합하면 방향 오류다 — T-Box 가 올바른 방향을 알려주므로
                    # 폐기 대신 교정할 수 있다(예: 1959[TIME]-P580-사람[PER] → 사람-P580-1959).
                    if self.repair and box.conforms(tt, pid, st):
                        sn, tn = tn, sn
                        _STATS["flipped"] += 1
                    else:
                        dropped += 1
                        continue
                kg_rels.append(Relation(label=pid, source_id=sn.id, target_id=tn.id,
                                        properties=meta))
                kept += 1
            _STATS["kept"] += kept
            _STATS["dropped"] += dropped

            node.metadata[KG_NODES_KEY] = kg_nodes
            node.metadata[KG_RELATIONS_KEY] = kg_rels
            return node

        async def acall(self, nodes, show_progress: bool = False, **kwargs):
            """모든 청크를 추출한다. 체크포인트로 중단 후 재개를 지원한다."""
            _STATS.update(kept=0, dropped=0, flipped=0)  # 한 프로세스에서 2회 인덱싱 시 누적 방지
            _CACHE.open(self.cache_path, total=len(nodes))
            try:
                jobs = [self._aextract(n) for n in nodes]
                return await run_jobs(
                    jobs, workers=self.num_workers, show_progress=show_progress,
                    desc="온톨로지 추출",
                )
            finally:
                tot = _STATS["kept"] + _STATS["dropped"]
                if tot:
                    _log(f"적합성 검증: 채택 {_STATS['kept']} · 폐기 {_STATS['dropped']} "
                         f"(폐기율 {_STATS['dropped'] / tot:.3f}) · 방향교정 {_STATS['flipped']}")
                _CACHE.close()

    return OntoExtractor


_OntoExtractor = _build_onto_extractor_cls()


class GraphRAGOnto(GraphRAGE2B):
    """T-Box 강제 추출 그래프 — 검색층은 graphrag_e2b 와 동일(변수를 추출로 격리)."""

    name = "graphrag_onto"

    def _extractor(self) -> Any:
        """2패스 온톨로지 추출기를 만든다.

        출력: _OntoExtractor. T-Box 경로는 cfg.tbox_path(없으면 기본 경로)에서 읽는다.
        """
        tbox_path = getattr(self.cfg, "tbox_path", None) or "config/docred_tbox.json"
        if not os.path.exists(tbox_path):
            raise FileNotFoundError(
                f"T-Box 가 없습니다: {tbox_path}. "
                "먼저 'python scripts/build_docred_tbox.py' 를 실행하세요."
            )
        return _OntoExtractor(
            llm=self._big_llm(),
            tbox_path=tbox_path,
            subsum_path=getattr(self.cfg, "subsum_path", None) or "",
            num_workers=getattr(self.cfg, "extract_workers", 1),
            cache_path=f"{self.persist_dir}_extract.jsonl",
            repair=bool(getattr(self.cfg, "tbox_repair", False)),
            exhaustive=bool(getattr(self.cfg, "extract_exhaustive", True)),
        )


def _build_onto_retriever_cls():
    """런타임에 온톨로지 인지 retriever 를 만든다(상위 import 순서 의존 회피).

    출력: OntoRetriever 클래스
    """
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, QueryBundle

    class OntoRetriever(BaseRetriever):
        """온톨로지 인지 검색(선행 5) — 질문에서 (관계, head) 를 복원해 **타입 제약 순회**.

        DocRED QA 는 `What is the {관계명} of {head}?` 템플릿이라 질문에서 **P-ID 와 head 를
        결정론적으로 복원**할 수 있다. 그러면 벡터 유사도 대신 **그래프를 직접 탄다**:
        head 노드의 엣지 중 라벨이 P **또는 P 의 하위 속성**(subsumption 하향 폐포)인 것을
        골라 그 근거 청크를 최상위로 올린다. 못 찾으면 기존 그래프+E5 검색으로 폴백한다.

        이게 온톨로지가 **검색에서** 하는 일이다 — 지금까지는 추출·채점에만 썼다.
        """

        def __init__(self, base, rerank, graph_store, docstore, tbox, rel2name, top_k):
            """온톨로지 조회 인덱스를 미리 만들어 둔다(질의마다 그래프를 훑지 않게).

            입력: base — 폴백 retriever / rerank — E5 재순위 / graph_store · docstore /
              tbox — TBox(subsumption 포함) / rel2name — P-ID→라벨 / top_k
            출력: 없음
            """
            super().__init__()
            self._base, self._rerank, self._top_k = base, rerank, top_k
            self._tbox, self._rel2name = tbox, rel2name
            # 라벨(소문자) → P-ID. 긴 라벨부터 매칭해야 'country' 가 'country of citizenship' 을 가로채지 않는다
            self._label2pid = sorted(((v.lower(), k) for k, v in rel2name.items()),
                                     key=lambda x: -len(x[0]))
            # P-ID → 하위 속성 집합(subsum 은 하위→상위이므로 역인덱스)
            self._desc: dict[str, set[str]] = {}
            for child, parents in tbox.subsum.items():
                for par in parents:
                    self._desc.setdefault(par, set()).add(child)
            # 파일명 → 청크 노드(문서당 1청크 전제)
            self._chunk = {}
            for n in docstore.docs.values():
                fn = n.metadata.get("file_name")
                if fn and fn not in self._chunk:
                    self._chunk[fn] = n
            # 정규화 엔티티명 → 그 이름이 나온 (라벨, 상대, 파일명) 목록
            self._out: dict[str, list[tuple[str, str, str]]] = {}
            for rel in graph_store.graph.relations.values():
                fn = (rel.properties or {}).get("file_name")
                if not fn:
                    continue
                a, b = _ir_norm(rel.source_id), _ir_norm(rel.target_id)
                self._out.setdefault(a, []).append((rel.label or "", b, fn))
                self._out.setdefault(b, []).append((rel.label or "", a, fn))  # 방향 오류 대비

        def _parse(self, q: str):
            """`What is the {관계명} of {head}?` 에서 (P-ID, head) 를 복원한다.

            입력: q — 질문 원문
            출력: (P-ID, head 정규화명) 또는 None(템플릿이 아니면)
            """
            s = q.strip().rstrip("?").strip()
            low = s.lower()
            if not low.startswith("what is the "):
                return None
            rest = s[len("what is the "):]
            for lab, pid in self._label2pid:
                if rest.lower().startswith(lab + " of "):
                    return pid, _ir_norm(rest[len(lab) + 4:])
            return None

        def _retrieve(self, query_bundle: QueryBundle):
            """온톨로지 조회 결과를 앞에 두고, 나머지는 그래프+E5 검색으로 채운다."""
            base = self._rerank.postprocess_nodes(
                self._base.retrieve(query_bundle), query_bundle=query_bundle)
            parsed = self._parse(query_bundle.query_str)
            if parsed is None:
                return base[: self._top_k]
            pid, head = parsed
            want = {pid} | self._desc.get(pid, set())
            files: list[str] = []
            for lab, _other, fn in self._out.get(head, []):
                if lab in want and fn not in files:
                    files.append(fn)
            # 부분일치 폴백은 쓰지 않는다 — 실측 정밀도 0.04(2/45)로 잡음이었다.
            # 정확일치만 쓰면 정밀도 1.00(22/22). 못 찾으면 그냥 폴백 검색에 맡긴다.
            hits = [NodeWithScore(node=self._chunk[f], score=1.0)
                    for f in files[:2] if f in self._chunk]
            seen = {h.node.node_id for h in hits}
            return (hits + [b for b in base if b.node.node_id not in seen])[: self._top_k]

    return OntoRetriever


def _ir_norm(s: str) -> str:
    """검색용 이름 정규화 — 채점기(eval_extraction.norm)와 같은 규칙."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", s.lower())).strip()


_OntoRetriever = _build_onto_retriever_cls()


class GraphRAGOntoIR(GraphRAGOnto):
    """온톨로지 인지 검색(선행 5) — 추출 그래프는 재사용하고 **검색만** 온톨로지로 바꾼다.

    persist_dir 을 기존 graphrag_onto 인덱스로 되돌려 **재추출 없이** 검색 전략만 비교한다
    (GraphRAGE2BL5 와 같은 관례). 변수는 검색층 하나.
    """

    name = "graphrag_onto_ir"

    def __init__(self, cfg: Any, llm: Any, embed_model: Any):
        """검색만 바꾸므로 인덱스 경로를 graphrag_onto 로 고정한다."""
        super().__init__(cfg, llm, embed_model)
        self.persist_dir = os.path.join(cfg.storage_dir, "graphrag_onto")

    def _make_engine(self) -> Any:
        """온톨로지 조회 + 그래프/E5 폴백을 합친 질의 엔진."""
        import json as _json

        import nest_asyncio

        nest_asyncio.apply()
        from llama_index.core.query_engine import RetrieverQueryEngine

        from .graphrag_e2b import _E5Rerank

        pool = max(self.cfg.top_k * self._RETRIEVE_MULT, self._RETRIEVE_MIN)
        tbox = TBox(getattr(self.cfg, "tbox_path", None) or "config/docred_tbox.json",
                    getattr(self.cfg, "subsum_path", None) or None)
        rel_info = getattr(self.cfg, "rel_info_path", None) or "config/docred_rel_info.json"
        rel2name = _json.load(open(rel_info, encoding="utf-8")) if os.path.exists(rel_info) else {}
        ret = _OntoRetriever(
            base=self._index.as_retriever(similarity_top_k=pool),
            rerank=_E5Rerank(embed_model=self.embed_model, top_n=self.cfg.top_k),
            graph_store=self._index.property_graph_store,
            docstore=self._index.storage_context.docstore,
            tbox=tbox, rel2name=rel2name, top_k=self.cfg.top_k,
        )
        return RetrieverQueryEngine.from_args(ret, llm=self._big_llm())


class GraphRAGTwoPass(GraphRAGE2B):
    """대조군 — graphrag_e2b 를 **2패스로 쪼개기만** 한 것(온톨로지 제약 없음).

    왜 필요한가: graphrag_onto 는 e2b 대비 ①2패스(LLM 호출 2배) ②타입 풀 정렬 ③망라 지시
    ④폐쇄 라벨+T-Box 를 **동시에** 바꿨다. 그래서 개선이 온톨로지 덕인지 계산량 2배 덕인지
    갈리지 않는다. 이 팔이 ①만 적용하므로:
      e2b → 2pass  = 호출 2배(+엔티티 목록 조건화) 효과
      2pass → onto = 온톨로지 패키지 효과
    프롬프트·정규화·끝점 처리 모두 e2b 와 같게 두고, 캐시·재시도·타임아웃은 onto 와 공유해
    추출기 구현 차이가 섞이지 않게 한다.
    """

    name = "graphrag_2pass"

    def _extractor(self) -> Any:
        """온톨로지 비활성 2패스 추출기를 만든다(T-Box 는 읽지 않는다)."""
        return _OntoExtractor(
            llm=self._big_llm(),
            tbox_path="",  # ontology=False 경로에선 참조하지 않음
            num_workers=getattr(self.cfg, "extract_workers", 1),
            cache_path=f"{self.persist_dir}_extract.jsonl",
            ontology=False,
        )
