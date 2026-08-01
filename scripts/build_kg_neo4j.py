"""KG 적재 — A-Box(엔티티·관계) + T-Box(클래스·속성·계층)를 **한 저장소(Neo4j)** 에.

왜 필요한가: 지금까지의 그래프는 형태만 KG 였다.
  · 노드 id 가 표면 문자열 · 저장소가 인메모리 JSON(Cypher/SPARQL 불가)
  · **T-Box(OWL)와 A-Box(LlamaIndex JSON)가 분리**돼 있어 인스턴스 추론이 원천 불가
이 스크립트가 둘을 같은 그래프에 넣어 **Cypher 다중홉·제약검증·시각화**를 가능하게 한다.

정체성 결정(실측 근거): 문서 스코프 IRI 는 **쓰지 않는다**. 교차문서로 겹치는 노드는 6.4%뿐이고
그 중 gold 가 "다른 대상"이라 한 15.3% 도 열어보면 대부분 표기 차이(`U.S.`/`the United States`)라
**쪼개는 손해가 고치는 이득보다 크다**. 대신 유니코드 폴딩 키로 전역 통합하고 **표면형을 별칭으로
보존**한다. 진짜 정체성(Wikidata QID) 링킹은 별도 과제로 남긴다.

라벨 네임스페이스: 같은 DB 에 이전 실험 그래프가 있을 수 있어 `DR_` 접두 라벨만 지우고 쓴다.

입력: --graph persist_dir / --tbox / --subsum / --neo4j 접속(환경변수)
출력: 없음(Neo4j 적재. 통계·검증 질의 결과 stdout)

사용: docker compose up -d neo4j; .venv/bin/python scripts/build_kg_neo4j.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict

from llama_index.core.graph_stores import SimplePropertyGraphStore
from neo4j import GraphDatabase


def key(s: str) -> str:
    """전역 엔티티 키 — 유니코드 폴딩 + 소문자 + 구두점 제거(`U.S.`=`US`)."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", s.lower())).strip()


def main() -> None:
    """A-Box + T-Box 를 Neo4j 에 적재하고 KG 로서의 능력을 질의로 확인한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred_noexh/graphrag_onto")
    ap.add_argument("--tbox", default="config/docred_tbox.json")
    ap.add_argument("--subsum", default="config/docred_subprop.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json")
    args = ap.parse_args()

    pg = SimplePropertyGraphStore.from_persist_dir(args.graph)
    tbox = json.load(open(args.tbox, encoding="utf-8"))
    subsum = json.load(open(args.subsum, encoding="utf-8")) if os.path.exists(args.subsum) else {}
    rel2name = json.load(open(args.rel_info, encoding="utf-8")) if os.path.exists(args.rel_info) else {}

    # ── A-Box 구성: 전역 키로 통합하되 표면형·타입·출처를 모은다 ──
    ents: dict[str, dict] = {}
    for n in pg.get():
        nm = getattr(n, "name", None)
        if not nm:
            continue
        k = key(nm)
        if not k:
            continue
        e = ents.setdefault(k, {"key": k, "name": nm, "aliases": set(), "cls": n.label or "MISC"})
        e["aliases"].add(nm)
        if len(nm) > len(e["name"]):     # 대표 표면형은 가장 정보량이 많은 것
            e["name"] = nm
    triples = []
    docs: dict[str, set] = defaultdict(set)
    for rel in pg.graph.relations.values():
        a, b = key(rel.source_id), key(rel.target_id)
        if not a or not b or a == b or a not in ents or b not in ents:
            continue
        doc = (rel.properties or {}).get("file_name") or ""
        triples.append((a, rel.label or "", b, doc))
        if doc:
            docs[doc] |= {a, b}

    drv = GraphDatabase.driver(os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
                               auth=("neo4j", os.environ.get("NEO4J_PASSWORD", "ragbench123")))
    with drv.session() as s:
        # 이전 실험 그래프를 보존하기 위해 DR_ 네임스페이스만 삭제한다
        for lb in ("DR_Entity", "DR_Class", "DR_Property", "DR_Doc"):
            s.run(f"MATCH (n:{lb}) DETACH DELETE n")
        s.run("CREATE CONSTRAINT dr_ent IF NOT EXISTS FOR (n:DR_Entity) REQUIRE n.key IS UNIQUE")
        s.run("CREATE CONSTRAINT dr_cls IF NOT EXISTS FOR (n:DR_Class) REQUIRE n.name IS UNIQUE")
        s.run("CREATE CONSTRAINT dr_prp IF NOT EXISTS FOR (n:DR_Property) REQUIRE n.pid IS UNIQUE")

        # ── T-Box: 클래스 · 속성 · 도메인/레인지 · subPropertyOf ──
        s.run("UNWIND $rows AS r MERGE (c:DR_Class {name: r})", rows=tbox["classes"])
        s.run("""UNWIND $rows AS r
                 MERGE (p:DR_Property {pid: r.pid}) SET p.label = r.label""",
              rows=[{"pid": p, "label": rel2name.get(p, m.get("label", p))}
                    for p, m in tbox["relations"].items()])
        s.run("""UNWIND $rows AS r
                 MATCH (p:DR_Property {pid: r.pid}), (c:DR_Class {name: r.cls})
                 MERGE (p)-[:DOMAIN]->(c)""",
              rows=[{"pid": p, "cls": c} for p, m in tbox["relations"].items() for c in m["domain"]])
        s.run("""UNWIND $rows AS r
                 MATCH (p:DR_Property {pid: r.pid}), (c:DR_Class {name: r.cls})
                 MERGE (p)-[:RANGE]->(c)""",
              rows=[{"pid": p, "cls": c} for p, m in tbox["relations"].items() for c in m["range"]])
        sub_rows = [{"c": c, "p": p} for c, ps in subsum.items() for p in ps
                    if c in tbox["relations"] and p in tbox["relations"]]
        s.run("""UNWIND $rows AS r
                 MATCH (a:DR_Property {pid: r.c}), (b:DR_Property {pid: r.p})
                 MERGE (a)-[:SUBPROPERTY_OF]->(b)""", rows=sub_rows)

        # ── A-Box: 엔티티 · INSTANCE_OF · 관계 · 출처 ──
        s.run("""UNWIND $rows AS r
                 MERGE (e:DR_Entity {key: r.key})
                 SET e.name = r.name, e.aliases = r.aliases, e.class = r.cls""",
              rows=[{"key": e["key"], "name": e["name"], "aliases": sorted(e["aliases"]),
                     "cls": e["cls"]} for e in ents.values()])
        s.run("""UNWIND $rows AS r
                 MATCH (e:DR_Entity {key: r.key}), (c:DR_Class {name: r.cls})
                 MERGE (e)-[:INSTANCE_OF]->(c)""",
              rows=[{"key": e["key"], "cls": e["cls"]} for e in ents.values()
                    if e["cls"] in set(tbox["classes"])])
        s.run("UNWIND $rows AS r MERGE (:DR_Doc {name: r})", rows=sorted(docs))
        s.run("""UNWIND $rows AS r
                 MATCH (e:DR_Entity {key: r.k}), (d:DR_Doc {name: r.d})
                 MERGE (e)-[:MENTIONED_IN]->(d)""",
              rows=[{"k": k, "d": d} for d, ks in docs.items() for k in ks])
        # 관계 타입: APOC 이 있으면 **P-ID 를 타입으로** 쓴다 — 전부 :REL 이면 브라우저
        # 시각화에서 관계가 구분되지 않아 KG 로서 읽히지 않는다. 없으면 단일 :REL 로 폴백.
        has_apoc = s.run("SHOW PROCEDURES YIELD name "
                         "WHERE name = 'apoc.create.relationship' RETURN count(*) AS c"
                         ).single()["c"] > 0
        rows = [{"a": a, "p": p, "b": b, "d": d} for a, p, b, d in triples]
        if has_apoc:
            # 관계는 타입이 하나뿐이라 라벨을 덧붙일 수 없다 → 타입=P-ID, 조회용 pid 속성 병기
            s.run("""UNWIND $rows AS r
                     MATCH (a:DR_Entity {key: r.a}), (b:DR_Entity {key: r.b})
                     CALL apoc.merge.relationship(a, r.p, {pid: r.p}, {doc: r.d}, b, {}) YIELD rel
                     RETURN count(rel)""", rows=rows)
        else:
            s.run("""UNWIND $rows AS r
                     MATCH (a:DR_Entity {key: r.a}), (b:DR_Entity {key: r.b})
                     MERGE (a)-[x:REL {pid: r.p}]->(b) SET x.doc = r.d""", rows=rows)

        # ── KG 로서 실제로 뭘 할 수 있나 — 질의로 확인 ──
        def one(q, **kw):
            return s.run(q, **kw).single()

        n_e = one("MATCH (n:DR_Entity) RETURN count(n) AS c")["c"]
        n_r = one("MATCH (:DR_Entity)-[x]->(:DR_Entity) RETURN count(x) AS c")["c"]
        n_c = one("MATCH (n:DR_Class) RETURN count(n) AS c")["c"]
        n_p = one("MATCH (n:DR_Property) RETURN count(n) AS c")["c"]
        n_s = one("MATCH (:DR_Property)-[x:SUBPROPERTY_OF]->() RETURN count(x) AS c")["c"]
        print(f"적재: 엔티티 {n_e} · 관계 {n_r} · 클래스 {n_c} · 속성 {n_p} · subPropertyOf {n_s}")

        # ① 제약검증(SHACL-lite) — T-Box 도메인/레인지를 어기는 인스턴스 트리플
        bad = one("""
            MATCH (a:DR_Entity)-[x]->(b:DR_Entity), (p:DR_Property {pid: x.pid})
            WHERE NOT EXISTS { MATCH (p)-[:DOMAIN]->(:DR_Class {name: a.class}) }
               OR NOT EXISTS { MATCH (p)-[:RANGE]->(:DR_Class {name: b.class}) }
            RETURN count(x) AS c""")["c"]
        print(f"① 제약검증(Cypher): 도메인/레인지 위반 트리플 {bad}/{n_r} ({bad / max(n_r, 1):.3f})")

        # ② subsumption 추론 — 하위 속성까지 포함한 관계 조회(P276 location 계열)
        base = one("MATCH (:DR_Entity)-[x {pid:'P276'}]->(:DR_Entity) RETURN count(x) AS c")["c"]
        infer = one("""
            MATCH (p:DR_Property)-[:SUBPROPERTY_OF*0..3]->(:DR_Property {pid:'P276'})
            WITH collect(DISTINCT p.pid) AS pids
            MATCH (:DR_Entity)-[x]->(:DR_Entity) WHERE x.pid IN pids RETURN count(x) AS c""")["c"]
        print(f"② subsumption 질의: P276 직접 {base} → 하위 속성 포함 {infer} (추론 이득 {infer - base})")

        # ③ 다중홉 — 2홉으로 닿는 엔티티쌍(그래프를 그래프로 쓰는 능력)
        two = one("""MATCH (a:DR_Entity)-[]->(:DR_Entity)-[]->(b:DR_Entity)
                     WHERE a <> b RETURN count(DISTINCT [a.key, b.key]) AS c""")["c"]
        print(f"③ 다중홉: 2홉으로 닿는 엔티티쌍 {two} (1홉 {n_r})")

        # ④ 허브 — 연결이 가장 많은 엔티티(탐색·시각화의 진입점)
        hubs = s.run("""MATCH (e:DR_Entity)-[x]-(:DR_Entity) RETURN e.name AS n, e.class AS c,
                        count(x) AS deg ORDER BY deg DESC LIMIT 5""").data()
        print("④ 허브:", ", ".join(f"{h['n']}[{h['c']}]:{h['deg']}" for h in hubs))
    drv.close()
    print("→ Neo4j 브라우저: http://localhost:7474  (neo4j/ragbench123)")
    print("   예: MATCH (a:DR_Entity)-[x]->(b:DR_Entity) RETURN a,x,b LIMIT 50")


if __name__ == "__main__":
    main()
