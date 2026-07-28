"""Re-DocRED(문서 단위 관계추출 gold) → 텍스트 코퍼스 + gold KG 추출.

왜 필요한가: 온톨로지/KG 검증(DESIGN 「온톨로지 확장」 로드맵 1순위)의 핵심은
"우리 그래프 추출이 **정답 문서-KG 를 재현하나**"(선행 2·6)를 채점하는 것이다.
Re-DocRED 는 각 문서에 **타입있는 엔티티(coref 해소) + Wikidata 관계(P-ID)** 를
gold 로 달아둔 재주석판(DocRED 의 false-negative 교정) → 그 재료를 우리 포맷으로 뽑는다.

- `docred` / `thunlp/docred` 는 dataset script 방식이라 최신 datasets 에서 폐기 →
  `tonytan48/Re-DocRED` 사용(train 3053 / validation 500 / test 500).
- 두 활용 경로 공통 선행: (A) 추출품질 채점 (B) 관계→QA 변환 — 둘 다 이 코퍼스+gold 필요.

재현성: 시드 셔플 후 슬라이스 → n=100 ⊂ n=200 nested(build_squad_bench 와 동일 관례).

입력: --n 문서 수 / --split / --data 코퍼스 / --gold gold KG JSON / --seed
출력: 없음(코퍼스 .md + gold KG JSON. 통계 stdout)

사용: .venv/bin/python scripts/build_docred_bench.py --n 200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re

from datasets import load_dataset


def doc_name(title: str) -> str:
    """문서 제목 → 코퍼스 파일명(제목 slug + md5 앞 6자리). build_hotpot/squad 와 동일 관례."""
    slug = re.sub(r"[^0-9A-Za-z]+", "_", title).strip("_")[:50]
    return f"{slug}_{hashlib.md5(title.encode()).hexdigest()[:6]}.md"


def doc_text(sents: list[list[str]]) -> str:
    """토큰화된 문장 리스트를 본문 문자열로. 토큰은 공백으로, 문장도 공백으로 잇는다."""
    return " ".join(" ".join(toks) for toks in sents).strip()


def gold_kg(ex: dict, rel2name: dict[str, str]) -> dict:
    """한 문서의 vertexSet/labels 를 (엔티티·관계) gold KG 로 변환.

    엔티티: 각 coref 클러스터의 첫 mention 을 canonical name, type 은 첫 mention type,
            나머지 표면형은 aliases. 관계: {h:이름, r:P-ID, r_name:라벨, t:이름}.

    입력: ex — Re-DocRED 예시(sents/vertexSet/labels/title) / rel2name — P-ID→라벨(없으면 P-ID)
    출력: {"entities":[...], "relations":[...]}
    """
    ents = []
    for cluster in ex["vertexSet"]:
        names = [m["name"] for m in cluster]
        ents.append({
            "name": names[0],
            "type": cluster[0]["type"],
            "aliases": sorted(set(names)),
        })
    rels = []
    for lab in ex["labels"]:
        h, t, r = lab["h"], lab["t"], lab["r"]
        rels.append({
            "h": ents[h]["name"],
            "r": r,
            "r_name": rel2name.get(r, r),
            "t": ents[t]["name"],
        })
    return {"entities": ents, "relations": rels}


def main() -> None:
    """Re-DocRED 를 시드 셔플해 앞 n문서로 코퍼스 + gold KG 를 만든다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--data", default="data/docred")
    ap.add_argument("--gold", default="config/docred_gold.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json",
                    help="Wikidata P-ID→라벨 매핑(있으면 관계 가독화). 없으면 P-ID 유지")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("tonytan48/Re-DocRED", split=args.split)
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)  # 한 번만 셔플 → nested
    picked = idx[: args.n]

    rel2name: dict[str, str] = {}
    if os.path.exists(args.rel_info):
        rel2name = json.load(open(args.rel_info, encoding="utf-8"))

    os.makedirs(args.data, exist_ok=True)
    gold: dict[str, dict] = {}
    for ex in ds.select(picked):
        fname = doc_name(ex["title"])
        if fname in gold:
            continue
        body = doc_text(ex["sents"])
        with open(os.path.join(args.data, fname), "w", encoding="utf-8") as f:
            f.write(f"# {ex['title']}\n\n{body}\n")
        gold[fname] = gold_kg(ex, rel2name)

    os.makedirs(os.path.dirname(args.gold), exist_ok=True)
    with open(args.gold, "w", encoding="utf-8") as f:
        json.dump(gold, f, ensure_ascii=False, indent=1)

    n_ent = sum(len(g["entities"]) for g in gold.values())
    n_rel = sum(len(g["relations"]) for g in gold.values())
    rel_types = {r["r"] for g in gold.values() for r in g["relations"]}
    named = "가독화됨" if rel2name else "P-ID 유지(rel-info 없음)"
    print(f"문서 {len(gold)} · 엔티티 {n_ent} · 관계 {n_rel} · 관계타입 {len(rel_types)}종 ({named})")
    print(f"→ {args.data}, {args.gold}")


if __name__ == "__main__":
    main()
