"""우리 추출 그래프를 **DocRED 공식 평가 프로토콜**로 채점한다 (F1 + Ign F1).

왜 필요한가 — `eval_extraction.py` 는 우리가 만든 자다. §(15) 에서 그 자로 낸 F1 을
공개 문헌 F1 옆에 놓았는데, **상한 테스트로 그 자가 고장난 것이 드러났다**: gold 를
그대로 예측으로 넣어도 P=0.611 / F1=0.758 (전역 표면형→gid 매핑의 first-wins 충돌).
→ 문헌과 비교하려면 **문헌이 쓰는 채점기**를 써야 한다.

채점 알고리즘은 추측하지 않고 공식 원본을 그대로 옮겼다(§7):
  thunlp/DocRED `code/evaluation.py` (CodaLab 제출 채점기)
  - std[(title, r, h_idx, t_idx)] 로 gold 구성, tot_relations = len(std)
  - 예측은 (title,h_idx,t_idx,r) 로 정렬 후 중복 제거
  - re_p = correct/len(submission) · re_r = correct/tot_relations
  - Ign F1: train 에 등장한 (h_name,t_name,r) 로 맞힌 건을 precision 의 분자·분모에서
    빼고, recall 은 원래 값을 그대로 써서 F1 재계산 (암기 점수 제거)

**우리 판단이 들어가는 유일한 지점 = 엔티티 링킹.** 우리 파이프라인은 표면 문자열을
뱉지 gold vertex 인덱스를 모른다. 그래서 문서별 vertexSet 의 **모든 mention 표면형**과
정규화 정확일치로만 링킹한다(퍼지매칭 금지 — §(11) 에서 부분일치 폴백이 정밀도 0.04 인
잡음임을 확인했다). 링킹 실패분의 처리는 두 모드로 **둘 다** 보고한다:
  strict — 링킹 실패 예측도 제출에 포함(절대 못 맞힘) → precision 분모에 산입. 공식과 동형.
  linked — 링킹 실패 예측은 제출에서 제외 → 링킹 손실을 뺀 상한.

입력: --graph persist_dir · --n/--split/--seed (코퍼스 재현) · --train-split
출력: 없음(P/R/F1/Ign F1 + 링킹 진단 stdout)

사용: .venv/bin/python scripts/eval_docred_official.py --graph storage_docred/graphrag_onto
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

from datasets import load_dataset
from llama_index.core.graph_stores import SimplePropertyGraphStore

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ragbench.onto import norm  # 정규화는 단일 정의

sys.path.insert(0, os.path.dirname(__file__))
from build_docred_bench import doc_name  # 파일명 규칙을 재구현하지 않는다


def load_gold_docs(split: str, n: int, seed: int) -> dict[str, dict]:
    """build_docred_bench 와 **동일한 셔플·슬라이스**로 우리 200문서를 원본째 복원.

    출력: {코퍼스 파일명: 원본 예시(title/vertexSet/labels)}
    """
    ds = load_dataset("tonytan48/Re-DocRED", split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out: dict[str, dict] = {}
    for ex in ds.select(idx[:n]):
        fname = doc_name(ex["title"])
        if fname not in out:
            out[fname] = ex
    return out


def gen_train_facts(split: str) -> set[tuple[str, str, str]]:
    """공식 gen_train_facts — train 의 모든 (head mention, tail mention, r) 조합."""
    ds = load_dataset("tonytan48/Re-DocRED", split=split)
    facts: set[tuple[str, str, str]] = set()
    for ex in ds:
        vs = ex["vertexSet"]
        for lab in ex["labels"]:
            for n1 in vs[lab["h"]]:
                for n2 in vs[lab["t"]]:
                    facts.add((n1["name"], n2["name"], lab["r"]))
    return facts


def link_tables(docs: dict[str, dict]) -> dict[str, dict[str, int]]:
    """문서별 {정규화 mention 표면형: vertex 인덱스}. 충돌 시 먼저 온 클러스터."""
    tables: dict[str, dict[str, int]] = {}
    for fname, ex in docs.items():
        t: dict[str, int] = {}
        for vi, cluster in enumerate(ex["vertexSet"]):
            for m in cluster:
                t.setdefault(norm(m["name"]), vi)
        tables[fname] = t
    return tables


def our_predictions(persist: str) -> list[tuple[str, str, str, str]]:
    """우리 그래프 → [(file_name, head 표면형, tail 표면형, 라벨)]. 문서 귀속은 관계 property."""
    pg = SimplePropertyGraphStore.from_persist_dir(persist)
    out = []
    for rel in pg.graph.relations.values():
        fn = (rel.properties or {}).get("file_name")
        if not fn:
            continue
        out.append((fn, rel.source_id, rel.target_id, rel.label or ""))
    return out


def to_pid(label: str, name2pid: dict[str, str]) -> str:
    """예측 라벨 → 공식 제출이 요구하는 P-ID.

    채점 완화가 아니라 **출력 형식 변환**이다 — CodaLab 제출 스키마가 P-ID 를 요구하므로
    어떤 시스템이든 자기 출력을 P-ID 로 옮겨 내야 한다. 자유 서술형 라벨(`located in` 등)이
    Wikidata 속성명과 정확히 일치하면 그 P-ID 로, 아니면 원문 그대로 둔다(=영원히 오답).
    """
    lp = label.strip().upper()
    if re.fullmatch(r"P\d+", lp):
        return lp
    return name2pid.get(norm(label), label)


def score(submission: list[dict], std: dict, title2vs: dict,
          train_facts: set) -> dict[str, float]:
    """공식 evaluation.py 의 채점부를 그대로 옮긴 것(evidence 축은 우리가 예측 안 하므로 제외)."""
    if not submission:
        return {"p": 0.0, "r": 0.0, "f1": 0.0, "ign_p": 0.0, "ign_f1": 0.0, "n_sub": 0}
    tmp = sorted(submission, key=lambda x: (x["title"], x["h_idx"], x["t_idx"], x["r"]))
    sub = [tmp[0]]
    for i in range(1, len(tmp)):
        a, b = tmp[i], tmp[i - 1]
        if (a["title"], a["h_idx"], a["t_idx"], a["r"]) != (b["title"], b["h_idx"], b["t_idx"], b["r"]):
            sub.append(a)

    correct_re = correct_in_train = 0
    for x in sub:
        title, h_idx, t_idx, r = x["title"], x["h_idx"], x["t_idx"], x["r"]
        if title not in title2vs:
            continue
        vs = title2vs[title]
        if (title, r, h_idx, t_idx) in std:
            correct_re += 1
            if any((n1["name"], n2["name"], r) in train_facts
                   for n1 in vs[h_idx] for n2 in vs[t_idx]):
                correct_in_train += 1

    tot = len(std)
    p = correct_re / len(sub)
    r = correct_re / tot if tot else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    den = len(sub) - correct_in_train
    ign_p = (correct_re - correct_in_train) / den if den else 0.0
    ign_f1 = 2 * ign_p * r / (ign_p + r) if ign_p + r else 0.0
    return {"p": p, "r": r, "f1": f1, "ign_p": ign_p, "ign_f1": ign_f1,
            "n_sub": len(sub), "correct": correct_re, "in_train": correct_in_train}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred/graphrag_onto")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rel-info", default="config/docred_rel_info.json",
                    help="P-ID→라벨. 예측 라벨을 공식 제출형식(P-ID)으로 옮기는 데 사용")
    ap.add_argument("--gold-as-pred", action="store_true",
                    help="상한 테스트 — gold 를 예측으로 넣어 F1==1.0 이 나오는지 확인")
    args = ap.parse_args()

    docs = load_gold_docs(args.split, args.n, args.seed)
    tables = link_tables(docs)
    title2vs = {ex["title"]: ex["vertexSet"] for ex in docs.values()}
    fname2title = {fn: ex["title"] for fn, ex in docs.items()}

    std = {}
    for ex in docs.values():
        for lab in ex["labels"]:
            std[(ex["title"], lab["r"], lab["h"], lab["t"])] = set(lab.get("evidence") or [])

    train_facts = gen_train_facts(args.train_split)
    rel2name = json.load(open(args.rel_info, encoding="utf-8"))
    name2pid = {norm(v): k for k, v in rel2name.items()}

    if args.gold_as_pred:
        preds = [(fn, ex["vertexSet"][l["h"]][0]["name"], ex["vertexSet"][l["t"]][0]["name"], l["r"])
                 for fn, ex in docs.items() for l in ex["labels"]]
    else:
        preds = our_predictions(args.graph)

    strict, linked = [], []
    n_unlinked = n_nodoc = 0
    for fn, h, t, r in preds:
        title = fname2title.get(fn)
        if title is None:
            n_nodoc += 1
            continue
        tb = tables[fn]
        r = to_pid(r, name2pid)
        hi, ti = tb.get(norm(h)), tb.get(norm(t))
        if hi is None or ti is None or hi == ti:
            n_unlinked += 1
            strict.append({"title": title, "h_idx": -1 - n_unlinked, "t_idx": -1, "r": r})
            continue
        item = {"title": title, "h_idx": hi, "t_idx": ti, "r": r}
        strict.append(item)
        linked.append(item)

    print("=" * 64)
    print(f"공식 DocRED 프로토콜 채점 — {args.graph}")
    print(f"  gold 문서 {len(docs)} · gold 관계 {len(std)} · train facts {len(train_facts):,}")
    print(f"  우리 예측 {len(preds)} → 링킹성공 {len(linked)} · 링킹실패 {n_unlinked}"
          f" ({n_unlinked / len(preds):.1%})" + (f" · 문서밖 {n_nodoc}" if n_nodoc else ""))
    print("-" * 64)
    for name, sub in (("strict(링킹실패=오답)", strict), ("linked(링킹실패 제외)", linked)):
        s = score(sub, std, title2vs, train_facts)
        print(f"[{name}]")
        print(f"  제출(중복제거) {s['n_sub']} · 정답 {s.get('correct', 0)}"
              f" · 그중 train 등장 {s.get('in_train', 0)}")
        print(f"  P={s['p']:.4f}  R={s['r']:.4f}  **F1={s['f1']:.4f}**"
              f"   |  Ign_P={s['ign_p']:.4f}  **Ign_F1={s['ign_f1']:.4f}**")
    print("-" * 64)
    print("  참고 공개수치(Re-DocRED/DocRED F1) — 지도학습 SOTA ~0.778 ·"
          " GPT-5-mini zero-shot 0.186 · GPT-3.5 zero-shot 0.067")
    print("=" * 64)


if __name__ == "__main__":
    main()
