"""그래프 추출 품질 채점 — 우리 그래프를 Re-DocRED gold KG 와 대조 (온톨로지 선행 6).

무엇을 재나: 우리 그래프 기법이 **문서의 정답 엔티티·연결을 재현하나**. §10.1 진단
("엔티티 이름만·연결 없음")을 gold 로 정량화한다.

★ 정직한 지표 선택 — **recall 중심**:
  DocRED gold 는 **관계에 등장하는 엔티티만** 주석(비망라적)이라, 우리가 gold 에 없는
  정당한 엔티티·엣지도 많이 뽑는다 → **precision 은 구조적으로 불공정**(참고용). 반면
  "gold 엔티티/연결을 우리가 잡았나"(recall)는 공정하다. (Re-DocRED 는 재현율 개선판이라
  precision 도 그나마 의미 있으나, 여전히 하한으로만 읽을 것.)

지표:
  · 엔티티 recall — gold 엔티티(별칭 포함) 중 우리 노드에 나타난 비율
  · 엣지 recall(무라벨·무방향) — gold 관계쌍 중 우리 그래프가 두 엔티티를 연결한 비율
  · 엣지 도달가능(both endpoints 잡음) vs 실제연결 분해 — 엔티티 누락 탓인지 엣지 누락 탓인지

비교는 **코퍼스 단위 집합 대조**(그래프가 전 문서를 한 그래프로 병합하므로). 라벨(P-ID)
매칭은 우리 추출기가 자유형 관계명을 뱉고 rel_info 매핑이 없어 2차 과제 → 여기선 무라벨.

사용: .venv/bin/python scripts/eval_extraction.py --graph storage_docred/graphrag_e2b
"""
from __future__ import annotations

import argparse
import json
import re

from llama_index.core.graph_stores import SimplePropertyGraphStore


def norm(s: str) -> str:
    """엔티티 이름 정규화 — 소문자·구두점 제거·공백 축약(표면형 매칭용)."""
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", str(s).lower())).strip()


def load_our_graph(persist: str) -> tuple[set[str], set[frozenset]]:
    """우리 그래프에서 정규화 엔티티 집합 + 무방향 엣지쌍 집합을 읽는다.

    입력: persist — graphrag_e2b persist_dir
    출력: (엔티티 정규화이름 집합, {frozenset({정규화src, 정규화tgt})} 엣지집합)
    """
    pg = SimplePropertyGraphStore.from_persist_dir(persist)
    ents = {norm(n.name) for n in pg.get() if getattr(n, "name", None)}
    ents.discard("")
    edges = set()
    for rel in pg.graph.relations.values():
        a, b = norm(rel.source_id), norm(rel.target_id)
        if a and b and a != b:
            edges.add(frozenset((a, b)))
    return ents, edges


def load_gold(path: str) -> tuple[list[set[str]], list[tuple[int, int]], list[str]]:
    """gold KG 를 엔티티(별칭집합 리스트) + 관계(엔티티 인덱스쌍)로 코퍼스 단위 병합.

    각 gold 엔티티는 canonical id(전역 인덱스)로, 별칭 정규화 집합을 갖는다. 관계는
    (head_id, tail_id). 문서마다 vertexSet 인덱스가 리셋되므로 전역 오프셋으로 병합.

    출력: (엔티티별 별칭정규화집합 리스트, 관계쌍 리스트, 관계 P-ID 리스트)
    """
    gold = json.load(open(path, encoding="utf-8"))
    ent_aliases: list[set[str]] = []
    rels: list[tuple[int, int]] = []
    rel_pids: list[str] = []
    for doc in gold.values():
        base = len(ent_aliases)
        for e in doc["entities"]:
            names = set(e.get("aliases") or []) | {e["name"]}
            ent_aliases.append({norm(x) for x in names} - {""})
        # 관계는 canonical 이름으로 저장돼 있으니, 이름→로컬인덱스 매핑으로 되짚음
        name2local = {e["name"]: i for i, e in enumerate(doc["entities"])}
        for r in doc["relations"]:
            h, t = name2local.get(r["h"]), name2local.get(r["t"])
            if h is not None and t is not None:
                rels.append((base + h, base + t))
                rel_pids.append(r["r"])
    return ent_aliases, rels, rel_pids


def main() -> None:
    """우리 그래프 vs gold KG 의 엔티티·엣지 recall 을 출력한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred/graphrag_e2b")
    ap.add_argument("--gold", default="config/docred_gold.json")
    args = ap.parse_args()

    our_ents, our_edges = load_our_graph(args.graph)
    gold_ents, gold_rels, _ = load_gold(args.gold)

    # 엔티티: gold 엔티티가 우리 노드집합에 별칭 하나라도 걸리면 hit
    ent_hit = [bool(al & our_ents) for al in gold_ents]
    ent_recall = sum(ent_hit) / len(gold_ents) if gold_ents else 0.0

    # 엣지: gold 관계쌍의 두 엔티티가 (a) 둘 다 우리 노드에 있고 (b) 우리 엣지로 연결됐나
    reachable = 0  # 양 끝 엔티티를 우리가 잡음
    connected = 0  # + 실제로 엣지 존재
    for h, t in gold_rels:
        if ent_hit[h] and ent_hit[t]:
            reachable += 1
            # h/t 의 별칭 중 우리 엣지에 실제로 연결된 쌍이 있나
            hit_h = gold_ents[h] & our_ents
            hit_t = gold_ents[t] & our_ents
            if any(frozenset((a, b)) in our_edges for a in hit_h for b in hit_t):
                connected += 1
    n_rel = len(gold_rels)
    edge_recall = connected / n_rel if n_rel else 0.0
    reach_rate = reachable / n_rel if n_rel else 0.0

    print(f"우리 그래프: 엔티티 {len(our_ents)} · 무방향 엣지 {len(our_edges)}")
    print(f"gold: 엔티티 {len(gold_ents)} · 관계 {n_rel}")
    print("-" * 44)
    print(f"엔티티 recall      : {ent_recall:.3f}  ({sum(ent_hit)}/{len(gold_ents)})")
    print(f"엣지 도달가능(양끝잡음): {reach_rate:.3f}  ({reachable}/{n_rel})")
    print(f"엣지 recall(실제연결) : {edge_recall:.3f}  ({connected}/{n_rel})")
    print("-" * 44)
    print("해석: 엔티티 recall 높은데 엣지 recall 낮으면 = 노드는 잡되 **연결(관계)을 못 만듦**")
    print("      (§10.1 '엔티티 이름만·연결 없음' 진단의 정량화). precision 은 gold 비망라라 생략.")


if __name__ == "__main__":
    main()
