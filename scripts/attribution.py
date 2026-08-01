"""귀속 정확성(attribution) — "맞은 답이 gold 문서에서 나왔나" 재계산 (비용 0).

왜: judge=정답이어도 gold 근거가 검색 안 됐으면 **우연/엉뚱근거로 맞은 것**(사전지식 누수
또는 무관 컨텍스트). faithfulness(검색 컨텍스트 근거)보다 좁게 — **정답 문서(gold) 근거**를 본다.

지표: attribution = P(gold 검색됨 | judge=1) — 정답 문항 중 gold 출처가 top-k 에 든 비율.
      낮으면 "맞았지만 근거는 틀림"이 많다는 뜻. (faithfulness 와 짝: 근거층 vs gold층)

기존 결과의 `retrieved`(출처)+`judge_correct` 와 평가셋 `relevant_sources` 로 post-hoc 계산.
랭크형(파일명 있는) 기법만 — HippoRAG 은 원문 문단 반환(파일명 소실)이라 제외.

사용: .venv/bin/python scripts/attribution.py
"""
from __future__ import annotations

import json

import yaml

BENCHES = [("squad400", "단일사실"), ("hotpot400", "다중홉"), ("docred400", "관계")]
METHODS = ["standard", "bm25", "hybrid", "raptor"]


def _noans(a: str) -> bool:
    return str(a).strip().upper().startswith("NO_ANSWER")


def main() -> None:
    """기법×벤치 귀속 정확성 표를 계산·출력하고 JSON 으로 저장한다."""
    evalsets = {
        b: {it["question"]: set(it.get("relevant_sources") or [])
            for it in yaml.safe_load(open(f"config/eval_{b}.yaml", encoding="utf-8"))}
        for b, _ in BENCHES
    }
    out: dict[str, dict] = {}
    hdr = f'{"기법":<10}' + "".join(f"{lab:>14}" for _, lab in BENCHES)
    print(hdr)
    for m in METHODS:
        cells = []
        for b, _ in BENCHES:
            try:
                per = json.load(open(f"results/local_eval/{m}_{b}.json", encoding="utf-8"))["report"]["per_item"]
            except FileNotFoundError:
                cells.append(None); continue
            rel = evalsets[b]
            # 정답이며 채점 가능한 문항만(judge=1)
            correct = [r for r in per if r.get("judge_correct") == 1 and rel.get(r["question"])]
            if not correct:
                cells.append(None); continue
            attributed = sum(
                1 for r in correct
                if set(r.get("retrieved") or []) & rel[r["question"]]
            )
            cells.append((attributed / len(correct), len(correct)))
        out[m] = {b: cells[i] for i, (b, _) in enumerate(BENCHES)}
        row = f"{m:<10}"
        for c in cells:
            row += (f"{c[0]:>10.2%}(n{c[1]})" if c else f"{'—':>14}")
        print(row)
    json.dump(out, open("results/local_eval/attribution_table.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n저장 → results/local_eval/attribution_table.json")
    print("해석: 정답 문항 중 gold 출처가 top-k 에 든 비율. 낮으면 '맞았지만 gold 근거 아님'(우연/누수).")


if __name__ == "__main__":
    main()
