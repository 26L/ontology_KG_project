"""엔티티 해소(온톨로지 선행 3) — 표면형 → canonical id(A-Box 정체성) + gold 대비 채점.

왜 필요한가(목표가 바뀌면 판단도 바뀐다):
  앞서 "엔티티 해소는 헤드룸 없음"이라 기록했는데, 그건 **DocRED 엣지 recall** 기준이었다.
  **KG 정체성** 목적에서는 이야기가 다르다 — 지금 그래프의 노드 id 는 **표면 문자열**이라
  ① `Obama` 와 `Barack Obama` 가 다른 노드이고 ② 반대로 문자열이 같으면 **다른 문서의 다른
  대상이 한 노드로 뭉친다**(gold 별칭의 8.9% 가 2개 이상 엔티티에 공유 — `two`·`american`).
  KG 로 쓰려면 canonical id 가 필수다.

설계(결정론적 · LLM 0):
  · **문서 단위로 클러스터링** — 전역 문자열 병합이 만드는 교차문서 오염을 먼저 끊는다
  · 같은 정규화 이름 → 같은 클러스터
  · 같은 타입 + 토큰열이 **접두/접미**(2토큰 이상) → 병합 (`Raimundo Fernandez Villaverde` ⊂
    `Raimundo Fernandez Villaverde, Marquis of Pozo Rubio`). 단일 토큰 포함은 금지 —
    `Madrid` ⊂ `Central University of Madrid` 같은 오병합을 막는다
  · IRI = `dr:{문서슬러그}#{정규화 canonical}` — 문서 스코프라 교차문서 충돌이 없다

채점: gold 의 coref 클러스터(엔티티별 aliases)와 **쌍대 precision/recall**. 비교 기준선은
  ① 병합 안 함(각 표면형이 별개) ② 전역 문자열 병합(현재 그래프의 방식).

입력: --graph persist_dir / --gold gold KG / --out canonical 매핑 JSON
출력: 없음(매핑 JSON 저장, 채점표 stdout)

사용: .venv/bin/python scripts/resolve_entities.py --graph storage_docred_noexh/graphrag_onto
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import combinations

from llama_index.core.graph_stores import SimplePropertyGraphStore


def norm(s: str) -> str:
    """표면형 정규화 — 유니코드 폴딩 + 소문자 + 구두점 제거(채점기와 동일 규칙)."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", s.lower())).strip()


def seq(s: str) -> list[str]:
    """정규화 이름의 토큰열."""
    return [t for t in norm(s).split() if t]


def is_affix(short: list[str], long_: list[str]) -> bool:
    """short 가 long_ 의 접두/접미인가 — 2토큰 이상만 허용(단일토큰 오병합 방지)."""
    if len(short) < 2 or len(short) >= len(long_):
        return False
    return long_[:len(short)] == short or long_[-len(short):] == short


def cluster_doc(names: list[str], types: dict[str, str]) -> dict[str, str]:
    """한 문서의 표면형들을 canonical 로 묶는다.

    입력: names — 이 문서에 등장한 표면형(원본) / types — 표면형→클래스
    출력: {표면형: canonical 표면형}
    """
    uniq = sorted(set(names), key=lambda x: (-len(seq(x)), x))  # 긴 이름부터 대표 후보
    parent: dict[str, str] = {n: n for n in uniq}
    by_norm: dict[str, str] = {}
    for n in uniq:  # ① 정규화 동일 → 병합
        k = norm(n)
        if k in by_norm:
            parent[n] = by_norm[k]
        else:
            by_norm[k] = n
    for a in uniq:  # ② 같은 타입 + 접두/접미 → 짧은 쪽을 긴 쪽으로 흡수
        for b in uniq:
            if a is b or types.get(a) != types.get(b):
                continue
            if is_affix(seq(b), seq(a)):
                ra, rb = parent[a], parent[b]
                if ra != rb:
                    parent[b] = ra
    # 경로 압축
    def find(x: str) -> str:
        seen = set()
        while parent[x] != x and x not in seen:
            seen.add(x)
            x = parent[x]
        return x
    return {n: find(n) for n in uniq}


def pairwise(clusters: dict[str, str], scope: set[str]) -> set[frozenset]:
    """클러스터를 '같은 대상' 쌍 집합으로 — 쌍대 P/R 계산용(scope 안의 표면형만)."""
    grp: dict[str, list[str]] = defaultdict(list)
    for n, c in clusters.items():
        if norm(n) in scope:
            grp[c].append(norm(n))
    out: set[frozenset] = set()
    for members in grp.values():
        for a, b in combinations(sorted(set(members)), 2):
            out.add(frozenset((a, b)))
    return out


def main() -> None:
    """문서 단위 엔티티 해소를 수행하고 gold coref 대비 쌍대 P/R 을 보고한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred_noexh/graphrag_onto")
    ap.add_argument("--gold", default="config/docred_gold.json")
    ap.add_argument("--out", default=None, help="canonical 매핑 JSON(기본: <graph>_canonical.json)")
    args = ap.parse_args()
    out_path = args.out or f"{args.graph.rstrip('/')}_canonical.json"

    pg = SimplePropertyGraphStore.from_persist_dir(args.graph)
    node_type = {n.name: (n.label or "") for n in pg.get() if getattr(n, "name", None)}
    # 문서 단위 표면형 수집 — 엣지의 provenance(file_name)로 스코프를 되살린다
    doc_names: dict[str, set[str]] = defaultdict(set)
    for rel in pg.graph.relations.values():
        fn = (rel.properties or {}).get("file_name")
        if not fn:
            continue
        doc_names[fn].add(rel.source_id)
        doc_names[fn].add(rel.target_id)

    gold = json.load(open(args.gold, encoding="utf-8"))
    tp = fp = fn_ = 0          # 문서단위 해소
    tp0 = fp0 = fn0 = 0        # 기준선 ①: 병합 안 함
    tpg = fpg = fng = 0        # 기준선 ②: 전역 문자열 병합(현재 방식)
    mapping: dict[str, dict[str, str]] = {}
    n_surf = n_canon = 0

    # 기준선 ②용 — 전역에서 같은 정규화 문자열이면 같은 대상으로 본 것과 동일
    for fname, g in gold.items():
        names = sorted(doc_names.get(fname, ()))
        if not names:
            continue
        clusters = cluster_doc(names, node_type)
        slug = os.path.splitext(fname)[0]
        mapping[fname] = {n: f"dr:{slug}#{norm(c).replace(' ', '_')}" for n, c in clusters.items()}
        n_surf += len(clusters)
        n_canon += len(set(clusters.values()))

        # gold coref: 엔티티별 별칭집합 → 같은 대상 쌍
        alias2gold: dict[str, int] = {}
        gold_pairs: set[frozenset] = set()
        for gi, e in enumerate(g["entities"]):
            al = {norm(x) for x in (set(e.get("aliases") or []) | {e["name"]})} - {""}
            for a in al:
                alias2gold.setdefault(a, gi)
            for a, b in combinations(sorted(al), 2):
                gold_pairs.add(frozenset((a, b)))
        scope = set(alias2gold)  # gold 가 아는 표면형만 채점(나머지는 정오 판정 불가)

        ours = pairwise(clusters, scope)
        base0: set[frozenset] = set()                      # 병합 안 함 → 쌍 없음
        glob = pairwise({n: norm(n) for n in clusters}, scope)  # 정규화 문자열이 같을 때만

        for got, (a, b, c) in ((ours, ("t", "f", "n")), (base0, ("t0", "f0", "n0")), (glob, ("tg", "fg", "ng"))):
            hit = len(got & gold_pairs)
            miss = len(gold_pairs - got)
            extra = len(got - gold_pairs)
            if a == "t":
                tp += hit; fp += extra; fn_ += miss
            elif a == "t0":
                tp0 += hit; fp0 += extra; fn0 += miss
            else:
                tpg += hit; fpg += extra; fng += miss

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=1)

    def pr(t: int, fpx: int, fnx: int, label: str) -> None:
        p = t / (t + fpx) if t + fpx else 1.0
        r = t / (t + fnx) if t + fnx else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"  {label:28} P={p:.3f} R={r:.3f} F1={f1:.3f}  (맞은쌍 {t} · 틀린쌍 {fpx} · 놓친쌍 {fnx})")

    print(f"문서 {len(mapping)} · 표면형 {n_surf} → canonical {n_canon} "
          f"(축약률 {1 - n_canon / max(n_surf, 1):.3f})")
    print("gold coref 대비 쌍대 채점:")
    pr(tp0, fp0, fn0, "① 병합 안 함(기준선)")
    pr(tpg, fpg, fng, "② 전역 문자열 병합(현재)")
    pr(tp, fp, fn_, "③ 문서단위 해소(이 스크립트)")
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
