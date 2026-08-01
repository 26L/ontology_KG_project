"""Re-DocRED train split → T-Box lite(클래스 · 관계 · 도메인/레인지) 유도.

왜 데이터에서 뽑나: 도메인/레인지 표를 손으로 쓰면 §7 "알고리즘을 추측으로 작성하지
않는다"에 어긋나고, gold 채점 대상과 어긋난 스키마를 만들 위험이 있다. Re-DocRED 는
각 엔티티에 NER 타입(PER/ORG/LOC/TIME/NUM/MISC), 각 관계에 Wikidata P-ID 를 달아두므로
`(head 타입, P-ID, tail 타입)` 빈도를 세면 **관측된 T-Box** 가 그대로 나온다.

누수 방지(중요): 평가 코퍼스는 validation split 에서 뽑았다(build_docred_bench 기본값).
따라서 T-Box 는 **train 에서만** 유도하고, 커버리지 검증만 validation 으로 한다.

이 T-Box 의 쓰임(진단 §Stage1-2 결과 반영):
  - 라벨 축 — 연결된 쌍조차 라벨 정확일치 1.3% → 자유 서술형 대신 **허용 P-ID 로 제약**
  - 물량 축 — 타입쌍이 허용하는 관계 후보만 남겨 **후보 공간을 가지치기**(Pass B 분류용)

입력: --split / --min-count 최소 관측수 / --out 출력 경로 / --verify-split 커버리지 검증
출력: 없음(T-Box JSON 저장. 통계·커버리지 stdout)

사용: .venv/bin/python scripts/build_docred_tbox.py
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

from datasets import load_dataset


def triples(ds) -> Counter:
    """(head 타입, P-ID, tail 타입) 관측 빈도. 엔티티 타입은 coref 클러스터 첫 mention 기준."""
    cnt: Counter = Counter()
    for ex in ds:
        types = [c[0]["type"] for c in ex["vertexSet"]]
        for lab in ex["labels"]:
            h, t, r = lab["h"], lab["t"], lab["r"]
            if 0 <= h < len(types) and 0 <= t < len(types):
                cnt[(types[h], r, types[t])] += 1
    return cnt


def coverage(cnt: Counter, allowed: set[tuple[str, str, str]]) -> tuple[int, int]:
    """관측 빈도 중 allowed 에 포함된 비율 — 임계값이 얼마나 자르는지 보는 용도."""
    tot = sum(cnt.values())
    kept = sum(v for k, v in cnt.items() if k in allowed)
    return kept, tot


def main() -> None:
    """train 에서 T-Box 를 유도해 저장하고, validation 커버리지로 검증한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--verify-split", default="validation")
    ap.add_argument("--min-count", type=int, default=1,
                    help="허용쌍으로 채택할 최소 관측수(1=전부 유지, 재현율 보수적 선택)")
    ap.add_argument("--out", default="config/docred_tbox.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json")
    args = ap.parse_args()

    train = load_dataset("tonytan48/Re-DocRED", split=args.split)
    cnt = triples(train)

    rel2name: dict[str, str] = {}
    if os.path.exists(args.rel_info):
        rel2name = json.load(open(args.rel_info, encoding="utf-8"))

    # ── 임계값별 커버리지: min-count 를 데이터로 고르기 위한 근거 ──────────
    print(f"[{args.split}] 문서 {len(train)} · 관측 (타입,관계,타입) 조합 {len(cnt)}종 "
          f"· 총 관계 {sum(cnt.values())}")
    for th in (1, 2, 3, 5, 10):
        allow = {k for k, v in cnt.items() if v >= th}
        kept, tot = coverage(cnt, allow)
        print(f"  min-count≥{th:<3} 조합 {len(allow):4}종 · 관계 커버 {kept / tot:.4f}")

    allowed = {k for k, v in cnt.items() if v >= args.min_count}

    # ── T-Box 구성: 관계별 도메인/레인지 + 타입쌍별 허용 관계(후보 가지치기용) ──
    rels: dict[str, dict] = defaultdict(
        lambda: {"label": "", "count": 0, "domain": Counter(), "range": Counter(), "pairs": Counter()})
    by_pair: dict[str, Counter] = defaultdict(Counter)
    for (ht, r, tt), v in cnt.items():
        if (ht, r, tt) not in allowed:
            continue
        e = rels[r]
        e["label"] = rel2name.get(r, r)
        e["count"] += v
        e["domain"][ht] += v
        e["range"][tt] += v
        e["pairs"][f"{ht}|{tt}"] += v
        by_pair[f"{ht}|{tt}"][r] += v

    tbox = {
        "source": f"tonytan48/Re-DocRED[{args.split}]",
        "min_count": args.min_count,
        "classes": sorted({t for k in allowed for t in (k[0], k[2])}),
        "relations": {
            r: {
                "label": e["label"],
                "count": e["count"],
                "domain": dict(e["domain"].most_common()),
                "range": dict(e["range"].most_common()),
                "pairs": dict(e["pairs"].most_common()),
            }
            for r, e in sorted(rels.items(), key=lambda kv: -kv[1]["count"])
        },
        # 타입쌍 → 그 쌍에서 관측된 관계(빈도순). Pass B 후보 가지치기의 핵심 인덱스.
        "allowed_by_pair": {p: [r for r, _ in c.most_common()] for p, c in sorted(by_pair.items())},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(tbox, f, ensure_ascii=False, indent=1)

    print(f"\nT-Box: 클래스 {len(tbox['classes'])}종 {tbox['classes']} · 관계 {len(tbox['relations'])}종 "
          f"· 타입쌍 {len(tbox['allowed_by_pair'])}종")
    cands = [len(v) for v in tbox["allowed_by_pair"].values()]
    print(f"타입쌍당 허용 관계 후보: 중앙 {sorted(cands)[len(cands) // 2]} · 최대 {max(cands)} "
          f"(제약 없으면 {len(tbox['relations'])}) → 후보 공간 가지치기 효과")

    # ── 검증: 평가에 쓰는 split 의 gold 관계를 이 T-Box 가 몇 % 설명하나 ──
    ver = load_dataset("tonytan48/Re-DocRED", split=args.verify_split)
    vcnt = triples(ver)
    kept, tot = coverage(vcnt, allowed)
    unseen = {k for k in vcnt if k not in allowed}
    print(f"\n[{args.verify_split}] 커버리지: {kept}/{tot} = {kept / tot:.4f} "
          f"(미관측 조합 {len(unseen)}종 / {sum(vcnt[k] for k in unseen)}건)")
    print("→ 커버리지가 낮으면 화이트리스트가 과도하게 좁다는 뜻(재현율을 깎는다).")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
