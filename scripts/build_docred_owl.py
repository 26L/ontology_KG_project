"""T-Box(JSON) + Wikidata 속성 계층 → 형식 온톨로지(OWL/Turtle) + subsumption 닫힘.

왜 이게 "형식 온톨로지"의 유일하게 정직한 경로인가:
  DocRED gold 에는 **클래스 is-a 계층이 없다**(PER/ORG/LOC/TIME/NUM/MISC 는 평면). 손으로
  계층을 지어내면 §7("추측 금지") 위반이고 채점할 gold 도 없다. 반면 **관계 쪽은 Wikidata 가
  `P1647(subproperty of)` 로 실제 계층을 제공**한다 — 추측이 아니고, 우리 gold 가 P-ID 라서
  **subsumption 추론의 값어치를 직접 채점**할 수 있다.

무엇을 만드나:
  · `owl:Class` 6종(평면 — 계층 없음을 명시적으로 기록)
  · `owl:ObjectProperty` 96종 + `rdfs:domain`/`rdfs:range`(관측 유도 T-Box) + `rdfs:label`
  · `rdfs:subPropertyOf` — Wikidata P1647 을 BFS 로 따라가 조상까지 수집
  · owlrl 로 RDFS 폐포를 물질화 → 하위→상위 닫힘 맵을 JSON 으로 내보내 채점기가 쓴다

입력: --tbox T-Box JSON / --rel-info P-ID→라벨 / --cache Wikidata 응답 캐시 / --depth BFS 깊이
출력: 없음(TTL + 닫힘 JSON 저장, 통계 stdout)

사용: .venv/bin/python scripts/build_docred_owl.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

WD = Namespace("http://www.wikidata.org/entity/")
NS = Namespace("http://ragbench.local/docred#")
_UA = {"User-Agent": "ragbench/0.1 (ontology track)"}


def fetch_superprops(pids: list[str], cache_path: str, depth: int) -> dict[str, list[str]]:
    """P1647(subproperty of) 을 BFS 로 따라가 {P-ID: [상위 P-ID]} 를 만든다.

    우리 96종의 상위가 96종 밖일 수 있으므로(P159→P7153) 조상까지 수집해야 닫힘이 맞다.
    응답은 캐시에 저장해 재실행 시 네트워크를 타지 않는다(재현성).

    입력: pids — 시작 P-ID / cache_path — JSON 캐시 / depth — BFS 최대 깊이
    출력: {P-ID: 상위 P-ID 목록}
    """
    cache: dict[str, list[str]] = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))

    frontier, seen = list(pids), set(pids)
    for _ in range(depth):
        todo = [p for p in frontier if p not in cache]
        for i in range(0, len(todo), 50):  # wbgetentities 는 50개까지 한 번에
            batch = todo[i:i + 50]
            url = ("https://www.wikidata.org/w/api.php?action=wbgetentities"
                   f"&ids={'|'.join(batch)}&props=claims&format=json")
            for attempt in range(3):
                try:
                    data = json.load(urllib.request.urlopen(
                        urllib.request.Request(url, headers=_UA), timeout=30))
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            for pid, ent in data.get("entities", {}).items():
                sup = []
                for c in (ent.get("claims") or {}).get("P1647", []):
                    val = c.get("mainsnak", {}).get("datavalue", {}).get("value")
                    if isinstance(val, dict) and val.get("id"):
                        sup.append(val["id"])
                cache[pid] = sup
            time.sleep(0.2)  # 예의상 간격
        nxt = [q for p in frontier for q in cache.get(p, []) if q not in seen]
        seen.update(nxt)
        frontier = nxt
        if not frontier:
            break

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1, sort_keys=True)
    return cache


def main() -> None:
    """T-Box 를 OWL 로 직렬화하고 subsumption 닫힘을 내보낸다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tbox", default="config/docred_tbox.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json")
    ap.add_argument("--cache", default="config/docred_subprop_cache.json")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--out-ttl", default="config/docred_ontology.ttl")
    ap.add_argument("--out-closure", default="config/docred_subprop.json")
    args = ap.parse_args()

    tbox = json.load(open(args.tbox, encoding="utf-8"))
    rel2name = json.load(open(args.rel_info, encoding="utf-8")) if os.path.exists(args.rel_info) else {}
    pids = sorted(tbox["relations"])
    sup = fetch_superprops(pids, args.cache, args.depth)

    g = Graph()
    g.bind("owl", OWL); g.bind("rdfs", RDFS); g.bind("wd", WD); g.bind("dr", NS)

    # 클래스 — DocRED 6종. **평면이다**(gold 에 is-a 가 없어 계층을 짓지 않는다).
    for c in tbox["classes"]:
        g.add((NS[c], RDF.type, OWL.Class))
        g.add((NS[c], RDFS.label, Literal(c)))

    def cls_union(names: list[str]) -> URIRef | None:
        """도메인/레인지가 여러 클래스면 owl:unionOf 로 묶는다(단일이면 그대로)."""
        uris = [NS[n] for n in names if n in tbox["classes"]]
        if not uris:
            return None
        if len(uris) == 1:
            return uris[0]
        node = NS[f"Union_{'_'.join(sorted(set(names)))}"]
        if (node, RDF.type, OWL.Class) not in g:
            g.add((node, RDF.type, OWL.Class))
            col = Collection(g, BNode(), uris)
            g.add((node, OWL.unionOf, col.uri))
        return node

    # 관계 — ObjectProperty + domain/range + Wikidata subPropertyOf
    for pid, meta in tbox["relations"].items():
        p = WD[pid]
        g.add((p, RDF.type, OWL.ObjectProperty))
        g.add((p, RDFS.label, Literal(rel2name.get(pid, meta.get("label", pid)))))
        d = cls_union(list(meta["domain"]))
        r = cls_union(list(meta["range"]))
        if d is not None:
            g.add((p, RDFS.domain, d))
        if r is not None:
            g.add((p, RDFS.range, r))
    # 조상까지 포함해 계층 엣지를 모두 넣는다(닫힘이 끊기지 않게)
    for child, parents in sup.items():
        for par in parents:
            g.add((WD[child], RDFS.subPropertyOf, WD[par]))
            g.add((WD[par], RDF.type, OWL.ObjectProperty))

    n_before = len(g)
    from owlrl import DeductiveClosure, RDFS_Semantics
    DeductiveClosure(RDFS_Semantics).expand(g)   # subPropertyOf 전이 폐포 물질화

    # 닫힘 맵 — {하위 P-ID: [자기 자신 포함 모든 상위]} (우리 96종 밖 조상도 유지)
    closure: dict[str, list[str]] = {}
    for s, _, o in g.triples((None, RDFS.subPropertyOf, None)):
        if not (str(s).startswith(str(WD)) and str(o).startswith(str(WD))):
            continue
        c, p = str(s)[len(str(WD)):], str(o)[len(str(WD)):]
        if c != p:
            closure.setdefault(c, []).append(p)
    closure = {k: sorted(set(v)) for k, v in sorted(closure.items())}

    g.serialize(destination=args.out_ttl, format="turtle")
    with open(args.out_closure, "w", encoding="utf-8") as f:
        json.dump(closure, f, ensure_ascii=False, indent=1)

    has_parent = [p for p in pids if closure.get(p)]
    in_set = {(c, p) for c, ps in closure.items() for p in ps if c in tbox["relations"] and p in tbox["relations"]}
    print(f"OWL: 클래스 {len(tbox['classes'])}종(평면 — gold 에 is-a 없음) · 속성 {len(pids)}종")
    print(f"트리플 {n_before} → 폐포 후 {len(g)}")
    print(f"상위 속성을 가진 P-ID: {len(has_parent)}/{len(pids)} ({len(has_parent)/len(pids):.2f})")
    print(f"★ 양쪽 다 우리 96종 안인 (하위→상위) 쌍: {len(in_set)}  ← 채점에 실제로 쓰일 수 있는 것")
    for c, p in sorted(in_set)[:8]:
        print(f"    {c}({rel2name.get(c,c)}) ⊑ {p}({rel2name.get(p,p)})")
    print(f"저장: {args.out_ttl} · {args.out_closure}")


if __name__ == "__main__":
    main()
