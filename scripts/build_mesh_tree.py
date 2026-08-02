"""BioASQ 코퍼스에 쓰인 MeSH 디스크립터 → 트리번호(is-a 계층) 수집.

왜 필요한가: 온톨로지 축의 계층을 **우리가 만들지 않기 위해서**다. MeSH 는 NLM 이
관리하는 사람 큐레이션 시소러스이고, 트리번호는 `C04.588.274.761` 처럼
**prefix 가 곧 상위 개념**이라 subsumption 이 문자열 비교로 끝난다
(Wikidata P1647 처럼 BFS·추론기가 필요 없다).

  C04            신생물
  C04.588        부위별 신생물
  C04.588.274    소화기계 신생물
  C04.588.274.761  췌장 신생물   ← 하위일수록 길다

한 디스크립터가 트리번호를 여럿 가질 수 있다(다중 상속). 전부 보관한다.

출처: NLM MeSH SPARQL 엔드포인트(https://id.nlm.nih.gov/mesh/sparql) — 무료·등록 불필요.

입력: --mesh 코퍼스 MeSH 사이드카 / --out 트리번호 JSON
출력: 없음({UI: {"name":…, "tree":[번호…]}} JSON. 통계 stdout)

사용: .venv/bin/python scripts/build_mesh_tree.py
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request

SPARQL = "https://id.nlm.nih.gov/mesh/sparql"
UA = "ragbench/0.1 (RAG benchmark research; github.com/26L/RAG_project)"
BATCH = 120       # VALUES 절에 넣을 디스크립터 수


def query(uis: list[str]) -> list[tuple[str, str]]:
    """디스크립터 UI 묶음 → [(UI, 트리번호)]. VALUES 로 한 번에 묻는다."""
    vals = " ".join(f"mesh:{u}" for u in uis)
    q = ("PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#> "
         "PREFIX mesh: <http://id.nlm.nih.gov/mesh/> "
         f"SELECT ?d ?t WHERE {{ VALUES ?d {{ {vals} }} ?d meshv:treeNumber ?t }}")
    url = f"{SPARQL}?query={urllib.parse.quote(q)}&format=JSON&limit=5000"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            return [(b["d"]["value"].rsplit("/", 1)[-1], b["t"]["value"].rsplit("/", 1)[-1])
                    for b in d["results"]["bindings"]]
        except Exception:
            if attempt == 2:
                return []
            time.sleep(2 * (attempt + 1))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="config/bioasq_mesh.json")
    ap.add_argument("--out", default="config/mesh_tree.json")
    args = ap.parse_args()

    side = json.load(open(args.mesh, encoding="utf-8"))
    name_of = {x["ui"]: x["name"] for v in side.values() for x in v if x.get("ui")}
    uis = sorted(name_of)
    print(f"디스크립터 {len(uis):,}개 → MeSH SPARQL 조회")

    tree: dict[str, set[str]] = {}
    for i in range(0, len(uis), BATCH):
        for ui, tn in query(uis[i:i + BATCH]):
            tree.setdefault(ui, set()).add(tn)
        print(f"  … {min(i+BATCH, len(uis))}/{len(uis)} (누적 {len(tree)}개 해소)")
        time.sleep(0.3)

    out = {u: {"name": name_of[u], "tree": sorted(t)} for u, t in tree.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    multi = sum(1 for v in out.values() if len(v["tree"]) > 1)
    depth = [max(t.count(".") for t in v["tree"]) for v in out.values()]
    print(f"\n해소 {len(out):,}/{len(uis):,} · 다중상속(트리번호 2+) {multi:,}"
          f" · 최대깊이 중앙 {sorted(depth)[len(depth)//2]}")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
