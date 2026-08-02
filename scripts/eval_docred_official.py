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


_ART = ("the ", "a ", "an ")


def strip_art(s: str) -> str:
    """선행 관사 제거. `the united states` → `united states`. 결정론적·무손실."""
    for a in _ART:
        if s.startswith(a):
            return s[len(a):]
    return s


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


def link(surface: str, tb: dict[str, int], mode: str) -> int | None:
    """우리 표면형 → gold vertex 인덱스. 모드별로 관대함이 다르며 **효과는 공식 F1 로 판정**한다.

    exact   — 정규화 정확일치만 (§(17) 기본값. 모든 기존 수치가 이 모드)
    article — + 선행 관사 무시 (`United States` ↔ `the United States`). 무손실 추정
    span    — + 우리 스팬이 gold mention 을 **포함**하면 가장 긴 것으로 링킹
              (`Guantanamo Bay detention facility` → `Guantanamo Bay`).
              진단상 실패의 40~59% 가 여기(A1). 반대 방향(우리가 더 짧음)은 **안 한다** —
              `India ⊂ U.S. India Business Council` 처럼 다른 엔티티를 집을 위험이 크고,
              §(11)에서 부분일치 폴백이 정밀도 0.04 였던 전례가 있다.
    """
    ns = norm(surface)
    if not ns:
        return None
    if ns in tb:
        return tb[ns]
    if mode == "exact":
        return None
    a = strip_art(ns)
    if a in tb:
        return tb[a]
    for g, vi in tb.items():
        if strip_art(g) == a:
            return vi
    if mode != "span":
        return None
    cand = [(g, vi) for g, vi in tb.items() if g in ns and len(g) >= 3]
    if not cand:
        return None
    return max(cand, key=lambda x: len(x[0]))[1]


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


def diagnose_linking(preds, docs, tables, fname2title, name2pid) -> None:
    """링킹 실패(우리 표면형 → gold vertex 인덱스)를 원인별로 분해한다.

    왜 먼저 하나: §(17)에서 예측의 20~38% 가 gold 엔티티에 링킹조차 안 되는 게 드러났다.
    처방 후보는 ①스팬 정규화 ②엔티티 해소/QID 링킹 ③추출기 억제인데, **원인 분포를 모르면
    과녁을 빗나간다**(§(0) 진단에서 "청크 분리"가 0.000 으로 기각된 전례).

    분류(우선순위 순):
      A 스팬 불일치  — gold mention 과 부분/확장 관계(`the United States` ↔ `United States`)
                       → **결정론적 스팬 정규화로 회수 가능**
      B 표면 변이    — 문서 본문에는 있으나 gold mention 과 부분관계도 아님(축약·별칭 등)
                       → 엔티티 해소/QID 링킹이 겨냥하는 지점
      C 문서에 없음  — 본문에서 아예 찾을 수 없음(환각·재구성 문자열) → 추출기 문제
    """
    import collections
    doc_text_norm = {fn: norm(" ".join(" ".join(t) for t in ex["sents"]))
                     for fn, ex in docs.items()}
    cnt = collections.Counter()
    ex_a, ex_b, ex_c = [], [], []
    for fn, h, t, _r in preds:
        if fn not in fname2title:
            continue
        tb, body = tables[fn], doc_text_norm[fn]
        for s in (h, t):
            ns = norm(s)
            if not ns or ns in tb:
                continue                      # 링킹 성공한 끝점은 대상 아님
            sup = [g for g in tb if g in ns]      # 우리 스팬이 gold 를 **포함**(우리가 더 김)
            sub = [g for g in tb if ns in g]      # 우리 스팬이 gold 에 **포함됨**(우리가 더 짧음)
            if sup:
                cnt["A1 우리가 더 김(회수가능)"] += 1
                if len(ex_a) < 5:
                    ex_a.append((s, max(sup, key=len)))
            elif sub:
                cnt["A2 우리가 더 짧음(위험)"] += 1
                if len(ex_b) < 5:
                    ex_b.append((s, min(sub, key=len)))
            elif ns in body:
                cnt["B 표면 변이(QID 대상)"] += 1
                if len(ex_c) < 5:
                    ex_c.append((s, fn))
            else:
                cnt["C 문서에 없음"] += 1
                if len(ex_c) < 5:
                    ex_c.append((s, fn))
    tot = sum(cnt.values())
    print("-" * 64)
    print(f"[링킹 실패 원인 분해] 실패 끝점 {tot:,}건")
    for k in ("A1 우리가 더 김(회수가능)", "A2 우리가 더 짧음(위험)",
              "B 표면 변이(QID 대상)", "C 문서에 없음"):
        v = cnt[k]
        print(f"  {k:14s} {v:6,}  {v / tot:6.1%}" if tot else f"  {k}: 0")
    print(f"  A1 예시: {[f'{a} ⊃ {b}' for a, b in ex_a[:3]]}")
    print(f"  A2 예시: {[f'{a} ⊂ {b}' for a, b in ex_b[:3]]}")
    print(f"  B/C 예시: {[a for a, _ in ex_c[:4]]}")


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
    ap.add_argument("--link", default="exact", choices=("exact", "article", "span"),
                    help="엔티티 링킹 관대함. exact=기존 기본값(§17 수치) · article=관사 무시 "
                         "· span=+우리 스팬이 gold 를 포함하면 링킹. 효과는 공식 F1 로 판정")
    ap.add_argument("--diagnose", action="store_true",
                    help="링킹 실패 원인 분해(스팬 불일치 / 표면 변이 / 문서에 없음)")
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
        hi, ti = link(h, tb, args.link), link(t, tb, args.link)
        if hi is None or ti is None or hi == ti:
            n_unlinked += 1
            strict.append({"title": title, "h_idx": -1 - n_unlinked, "t_idx": -1, "r": r})
            continue
        item = {"title": title, "h_idx": hi, "t_idx": ti, "r": r}
        strict.append(item)
        linked.append(item)

    if args.diagnose:
        diagnose_linking(preds, docs, tables, fname2title, name2pid)

    print("=" * 64)
    print(f"공식 DocRED 프로토콜 채점 — {args.graph}  [링킹={args.link}]")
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
