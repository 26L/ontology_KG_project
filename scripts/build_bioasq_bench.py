"""BioASQ Task B(생의학 시맨틱 QA) 코퍼스 + 평가셋 생성 — 온톨로지 축 전용.

왜 필요한가: 지금까지의 평가셋은 **온톨로지 능력을 요구하는 문항이 하나도 없다**
(전부 "문단 찾아 → 답 읽기"). 그래서 "온톨로지는 답변을 못 올린다"는 결론이
*측정된 범위 안에서만* 참이다. 이 축을 그 공백에 넣는다.

BioASQ 가 맞는 이유(다른 후보를 실측으로 탈락시킨 뒤 고름 — DESIGN §(19)):
  · **정답이 문서 안에 있다** — 질문을 논문에서 사람이 만들었다.
    (LC-QuAD 2.0 은 정답이 Wikidata 인포박스 사실이라 위키 본문 등장률 27.6%로 탈락)
  · **문서가 짧다** — PubMed 초록 ~250단어. (위키 전문은 7,498단어 → 비용 $283 추정)
  · **list 유형** — "…를 모두 나열하라" 완전열거형. 온톨로지가 겨냥하는 바로 그 형태.
  · **MeSH** — 사람이 관리하는 진짜 is-a 계층. 사이드카로 뽑아두고 온톨로지 축에서 쓴다.
  · 문항당 근거 문서 중앙 17개 — **여러 문서에 흩어진 근거를 모으는** 과제라
    이 프로젝트의 「문서 연결성」 목표와 정합한다(HotpotQA 2홉보다 넓다).

빌더 구조는 [build_squad_bench.py] · [build_hotpot_bench.py] 와 동일.
차이점:
  · 코퍼스가 데이터셋에 번들돼 있지 않아 **PubMed E-utilities 로 초록을 받아온다**(무료·키 불필요).
  · gold 는 `documents`(관련 문서 전체)가 아니라 **`snippets` 의 문서**(실제 근거)로 잡는다.
  · MeSH 표제어는 코퍼스 본문에 넣지 않고 **사이드카 JSON** 으로 뺀다 —
    본문에 넣으면 온톨로지 정보가 검색에 새어 실험이 오염된다.
  · 재현성: 시드 셔플 후 슬라이스 → n=40 ⊂ n=340 (nested).

입력: --n 문항 수 / --types 유형 필터 / --data 코퍼스 / --out 평가셋 / --mesh 사이드카 / --seed
출력: 없음(코퍼스 .md + 평가셋 YAML + MeSH JSON. 통계 stdout)

사용: .venv/bin/python scripts/build_bioasq_bench.py --n 60 --types list,factoid
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import yaml
from datasets import load_dataset

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
UA = "ragbench/0.1 (RAG benchmark research; github.com/26L/RAG_project)"
BATCH = 150          # efetch 권장 배치
SLEEP = 0.4          # API 키 없이 3 req/s 상한 → 여유 있게

# answer_keywords 에서 뺄 기능어 — 포함 여부로 채점하므로 변별력이 없다.
_STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was"}


def pmid(url: str) -> str | None:
    """gold 문서 URL(http://…/pubmed/12345) → PMID."""
    m = re.search(r"/(\d+)\s*$", url or "")
    return m.group(1) if m else None


def keywords(text: str) -> list[str]:
    """참조 정답에서 채점용 내용어만 뽑는다(다른 빌더와 동일 규칙)."""
    toks = [t for t in re.findall(r"[0-9A-Za-z]+", text) if t.lower() not in _STOP]
    return toks or [text]


def fetch_abstracts(pmids: list[str]) -> dict[str, dict]:
    """PubMed E-utilities 로 초록·제목·MeSH 표제어를 받아온다.

    입력: pmids — PMID 리스트
    출력: {pmid: {"title":…, "abstract":…, "mesh":[{"ui","name","major"}…]}}
    """
    out: dict[str, dict] = {}
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i:i + BATCH]
        url = f"{EUTILS}?db=pubmed&retmode=xml&id={','.join(chunk)}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        xml = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    xml = r.read()
                break
            except Exception:
                if attempt == 2:
                    break
                time.sleep(2 * (attempt + 1))
        if not xml:
            print(f"  ! 배치 {i//BATCH} 실패 — 건너뜀")
            continue
        root = ET.fromstring(xml)
        for art in root.iter("PubmedArticle"):
            pid = art.findtext(".//PMID")
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            # 초록은 라벨(BACKGROUND/METHODS…)로 쪼개져 있어 순서대로 이어 붙인다
            parts = []
            for ab in art.iter("AbstractText"):
                lab = ab.get("Label")
                txt = "".join(ab.itertext()).strip()
                if txt:
                    parts.append(f"{lab}: {txt}" if lab else txt)
            mesh = []
            for mh in art.iter("MeshHeading"):
                d = mh.find("DescriptorName")
                if d is not None:
                    mesh.append({"ui": d.get("UI"), "name": (d.text or "").strip(),
                                 "major": d.get("MajorTopicYN") == "Y"})
            if pid and parts:
                out[pid] = {"title": title.strip(), "abstract": " ".join(parts), "mesh": mesh}
        print(f"  … {min(i+BATCH, len(pmids))}/{len(pmids)} 수집 (누적 {len(out)})")
        time.sleep(SLEEP)
    return out


def reference(row: dict) -> str:
    """BioASQ 유형별 참조 정답. list 는 정답 엔티티를 '; ' 로 잇는다(DocRED 복수정답 관례)."""
    ex, ideal = row.get("exact_answer"), row.get("ideal_answer")
    if row["type"] == "summary" or not ex:
        return (ideal or [""])[0]
    if row["type"] == "yesno":
        return ex[0] if isinstance(ex[0], str) else ex[0][0]
    # factoid/list: [[표기1, 표기2…], …] — 각 정답의 **첫 표기**를 대표로
    heads = [(e[0] if isinstance(e, list) else e) for e in ex]
    return "; ".join(str(h) for h in heads if h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--types", default="list,factoid",
                    help="쉼표 구분. list=완전열거(온톨로지 축 주인공)·factoid·yesno·summary")
    ap.add_argument("--data", default="data/bioasq")
    ap.add_argument("--out", default="config/eval_bioasq.yaml")
    ap.add_argument("--mesh", default="config/bioasq_mesh.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    want = {t.strip() for t in args.types.split(",") if t.strip()}
    ds = load_dataset("ssswwwxxx/bioasq-13b-golden", "all")
    rows = [r for sp in ds for r in ds[sp] if r["type"] in want]
    random.Random(args.seed).shuffle(rows)          # 한 번만 셔플 → 슬라이스는 nested
    picked = rows[: args.n]

    # 근거 문서(snippets)만 모은다 — `documents` 는 관련 문서 전체라 코퍼스가 과하게 커진다
    per_q: list[list[str]] = []
    need: set[str] = set()
    for r in picked:
        ids = [p for p in {pmid(x.get("document")) for x in (r["snippets"] or [])} if p]
        per_q.append(sorted(ids))
        need |= set(ids)

    print(f"문항 {len(picked)} ({args.types}) · 필요 PMID {len(need):,} → PubMed 수집")
    arts = fetch_abstracts(sorted(need))
    print(f"수집 완료 {len(arts):,}/{len(need):,}")

    os.makedirs(args.data, exist_ok=True)
    mesh_side: dict[str, list] = {}
    fname_of: dict[str, str] = {}
    for pid, a in arts.items():
        fname = f"PMID{pid}.md"
        with open(os.path.join(args.data, fname), "w", encoding="utf-8") as f:
            f.write(f"# {a['title']}\n\n{a['abstract']}\n")   # MeSH 는 본문에 넣지 않는다
        fname_of[pid] = fname
        mesh_side[fname] = a["mesh"]

    items = []
    for r, ids in zip(picked, per_q):
        srcs = [fname_of[p] for p in ids if p in fname_of]
        if not srcs:
            continue                                  # 근거 문서를 하나도 못 받은 문항은 제외
        ref = reference(r)
        items.append({
            "question": r["question"],
            "type": r["type"],                        # list / factoid / yesno / summary
            "relevant_sources": srcs,
            "answer_keywords": keywords(ref),
            "reference_answer": ref,
        })

    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(items, f, allow_unicode=True, sort_keys=False)
    with open(args.mesh, "w", encoding="utf-8") as f:
        json.dump(mesh_side, f, ensure_ascii=False, indent=1)

    words = sum(len(a["abstract"].split()) for a in arts.values())
    ntype: dict[str, int] = {}
    for it in items:
        ntype[it["type"]] = ntype.get(it["type"], 0) + 1
    print(f"\n문항 {len(items)} {ntype} · 문서 {len(arts):,} · 총 {words:,}단어"
          f" (평균 {words//max(len(arts),1)}단어)")
    print(f"문항당 근거 문서 평균 {sum(len(i['relevant_sources']) for i in items)/max(len(items),1):.1f}")
    print(f"→ {args.data}, {args.out}, {args.mesh}")


if __name__ == "__main__":
    main()
