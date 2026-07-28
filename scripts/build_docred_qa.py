"""Re-DocRED gold 관계 → QA 평가셋 (경로 B — 기존 QA 하니스로 문서 검증).

경로 A(추출품질 채점, eval_extraction.py)와 짝. B 는 gold 관계를 **자연어 질문**으로 바꿔
표준 QA 하니스(검색→생성→judge)로 돌린다. HotpotQA/SQuAD 에 이은 **관계 중심 문서 QA** 축.

변환: gold 관계 {head, r(P-ID), tail} → "What is the {라벨} of {head}?" (답=tail).
  · 라벨은 config/docred_rel_info.json(Wikidata P-ID→영문 라벨).
  · 같은 (문서·head·관계)에 tail 이 여럿이면 한 문항으로 묶어 **복수 정답** 처리
    (reference 는 join, keyword 는 전 tail — judge/keyword_recall 이 "아무거나 맞으면" 인정).
  · relevant_sources = 그 관계가 나온 문서(gold 는 doc_name 으로 키됨) → recall@k 산출.

재현성: (문서·head·관계) 그룹을 시드 셔플 후 슬라이스 → n=100 ⊂ n=400 nested.

입력: --gold / --rel-info / --n / --out / --seed
출력: 없음(평가셋 YAML. 문항 수 stdout)

사용: .venv/bin/python scripts/build_docred_qa.py --n 400
"""
from __future__ import annotations

import argparse
import json
import random
import re

import yaml

_STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was"}


def keywords(answer: str) -> list[str]:
    """정답에서 채점용 내용어만(build_hotpot/squad 와 동일 규칙)."""
    toks = [t for t in re.findall(r"[0-9A-Za-z]+", answer) if t.lower() not in _STOP]
    return toks or [answer]


def main() -> None:
    """gold 관계를 (문서·head·관계) 단위로 묶어 QA 평가셋을 만든다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="config/docred_gold.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="config/eval_docred400.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    rel2name = json.load(open(args.rel_info, encoding="utf-8"))

    # (doc, head, P-ID) → tail 집합 으로 묶어 복수정답 처리
    groups: dict[tuple[str, str, str], set[str]] = {}
    for doc_name, d in gold.items():
        for r in d["relations"]:
            key = (doc_name, r["h"], r["r"])
            groups.setdefault(key, set()).add(r["t"])

    keys = list(groups)
    random.Random(args.seed).shuffle(keys)  # 한 번만 셔플 → nested
    picked = keys[: args.n]

    items = []
    for doc_name, head, pid in picked:
        tails = sorted(groups[(doc_name, head, pid)])
        label = rel2name.get(pid, pid)
        ref = "; ".join(tails)
        kw = []
        for t in tails:
            kw += keywords(t)
        items.append({
            "question": f"What is the {label} of {head}?",
            "type": "relational",  # DocRED 문서내 관계 = 관계 중심 단일홉
            "relevant_sources": [doc_name],
            "answer_keywords": sorted(set(kw)),
            "reference_answer": ref,
        })

    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(items, f, allow_unicode=True, sort_keys=False)
    multi = sum(1 for it in items if ";" in it["reference_answer"])
    print(f"문항 {len(items)} → {args.out}  (복수정답 {multi}문항)")


if __name__ == "__main__":
    main()
