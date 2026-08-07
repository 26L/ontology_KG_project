"""온톨로지 질의 벤치마크 — "온톨로지 **없이** 얼마나 근접하는가"를 잰다.

왜 필요한가(VALIDATION 「재개 트리거 A 실행 설계」): 온톨로지 트랙의 결론은
*"값어치는 답변이 아니라 질의에 있다"* 인데, 그 근거가 **27배 하나뿐**이다
(§(12) `P276` 직접 27 → 추론 734, 관계 1종·질의 1개). 음성 결과는 n=400 씩 탄탄한데
유일한 양성만 일화라 비대칭이 심하다.

★ 순환논증 회피 — 이 벤치의 설계 핵심:
  gold 를 subsumption 으로 정의하고 subsumption 을 쓴 팔이 이기는 건 **동어반복**이다
  (§(13) "제약으로 걸러 만든 산출물을 같은 제약으로 채점"의 재발). 그래서 질문을 바꿨다:
    ✗ "온톨로지가 이기는가"        → 정의상 이긴다. 잴 가치 없음
    ✓ "온톨로지 **없이** 얼마나 근접하는가"  → 비용-효과 질문, 반증 가능
  gold = D(온톨로지)의 결과집합이므로 **D 점수는 보고하지 않는다.**
  측정 대상은 A(직접매칭)·B(LLM 확장)·C(임베딩 확장)의 **도달률**이다.

과제: "{상위 개념}에 해당하는 문서를 모두 찾아라"(하향 확장 열거).
  gold 하위 개념 = MeSH 트리번호 prefix 로 결정(NLM 사람 큐레이션, 외부)
  gold 문서      = 그 하위 개념을 PubMed 이 주석한 문서(외부)
  → 정답·계층·주석이 전부 외부다. 우리가 만드는 건 질문 형식뿐.

B·C 는 **같은 후보 풀**에서 고른다(진짜 하위 + 무작위 distractor) — 공정 비교를 위해.
C 는 정답 개수를 아는 **oracle-k** 로 뽑아 **관대하게** 준다(그래도 못 하면 확실한 음성).

입력: --mesh 사이드카 / --tree 트리번호 / --n 질의 수 / --repeat 결정론성 반복 / --config
출력: results/local_eval/onto_query_bench.json + 요약 stdout

사용: .venv/bin/python scripts/onto_query_bench.py --n 40
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv

load_dotenv()   # CLI 와 동일하게 .env 의 GEMINI_API_KEY 를 읽는다

from ragbench.core.config import Config
from ragbench.embeddings.factory import build_embed_model
from ragbench.llms.factory import build_llm

SEED = 42


def load(mesh_path: str, tree_path: str):
    side = json.load(open(mesh_path, encoding="utf-8"))
    tree = json.load(open(tree_path, encoding="utf-8"))
    docs_of: dict[str, set[str]] = defaultdict(set)      # UI → 문서집합
    for fn, items in side.items():
        for m in items:
            if m.get("ui"):
                docs_of[m["ui"]].add(fn)
    return side, tree, docs_of


def descendants(ui: str, tree: dict) -> set[str]:
    """트리번호 prefix 로 하위 개념을 구한다 — `C04.588` ⊃ `C04.588.274`. 추론기 불필요."""
    tns = tree.get(ui, {}).get("tree", [])
    if not tns:
        return set()
    out = set()
    for other, v in tree.items():
        if other == ui:
            continue
        if any(t.startswith(p + ".") for t in v.get("tree", []) for p in tns):
            out.add(other)
    return out


def pick_queries(tree: dict, docs_of: dict, n: int, ndoc: int) -> list[dict]:
    """subsumption 이 **실제로 필요한** 상위 개념만 고른다.

    조건: ①코퍼스에 하위 개념이 3종 이상 존재 ②하위까지 포함하면 문서가 직접 매칭보다 최소 2배
          ③너무 흔하지 않음(문서 20% 이하) — `Humans` 같은 건 변별력이 없다
    """
    cand = []
    for ui, v in tree.items():
        desc = {d for d in descendants(ui, tree) if docs_of.get(d)}
        if len(desc) < 3:
            continue
        direct = docs_of.get(ui, set())
        gold = set(direct)
        for d in desc:
            gold |= docs_of[d]
        if not gold or len(gold) > ndoc * 0.20:
            continue
        if len(gold) < max(2 * len(direct), 5):
            continue                      # subsumption 이득이 없으면 이 벤치의 대상이 아니다
        cand.append({"ui": ui, "name": v["name"], "desc": sorted(desc),
                     "direct": sorted(direct), "gold": sorted(gold)})
    cand.sort(key=lambda c: -len(c["desc"]))
    random.Random(SEED).shuffle(cand)     # 깊이·빈도 편중 방지
    return cand[:n]


def pool_for(q: dict, tree: dict, docs_of: dict, k_distract: int = 2) -> list[str]:
    """B·C 가 공유할 후보 풀 — 진짜 하위 + 무작위 distractor(코퍼스에 있는 것만)."""
    rng = random.Random(SEED + hash(q["ui"]) % 10000)
    others = [u for u in tree if u != q["ui"] and u not in set(q["desc"]) and docs_of.get(u)]
    return q["desc"] + rng.sample(others, min(len(q["desc"]) * k_distract, len(others)))


PROMPT = """You are given a MeSH concept and a list of candidate MeSH terms.

Concept: {name}

Candidates:
{cands}

Which candidates are **kinds of / subtypes of** "{name}" (i.e., narrower concepts under it in a
medical subject hierarchy)? Answer with the candidate numbers only, comma-separated. No prose.
If none, answer NONE."""


def arm_llm(q, pool, tree, llm) -> set[str]:
    """B. LLM 확장 — 온톨로지 없이 LLM 지식만으로 하위 개념을 고른다."""
    names = [tree[u]["name"] for u in pool]
    cands = "\n".join(f"{i+1}. {nm}" for i, nm in enumerate(names))
    try:
        txt = str(llm.complete(PROMPT.format(name=q["name"], cands=cands)))
    except Exception:
        return set()
    idx = {int(x) for x in re.findall(r"\d+", txt) if 1 <= int(x) <= len(pool)}
    return {pool[i - 1] for i in idx}


def arm_embed(q, pool, tree, embed) -> dict[str, set[str]]:
    """C. 임베딩 확장 — 정책별로 절단점을 다르게 잡는다.

    ★ 왜 정책이 여러 개인가: 초판은 **정답 개수를 아는 oracle-k** 로 top-k 를 뽑았다.
    실전에서는 k 를 모르므로 그 수치는 과대평가다. **gold 를 전혀 안 쓰는 절단 정책**만
    비교해야 정직하다. 임계값을 데이터에서 고르는 것도 또 다른 oracle 이라, 여기서는
    **파라미터가 없거나 사전 고정된** 정책만 쓴다:
      oracle  : top-|정답| — **참고용**(실전 불가)
      fixed10 : 무조건 top-10 — 사전 고정, gold 무관
      meansd  : 유사도 > 평균+1σ — 질의 안에서만 계산, gold 무관
      gap     : 정렬 후 **최대 낙차** 지점에서 절단 — 파라미터 0
    """
    import numpy as np
    names = [tree[u]["name"] for u in pool]
    vs = np.array(embed.get_text_embedding_batch(names, show_progress=False))
    qv = np.array(embed.get_text_embedding(q["name"]))
    sim = vs @ qv / (np.linalg.norm(vs, axis=1) * np.linalg.norm(qv) + 1e-9)
    order = list(sim.argsort()[::-1])
    srt = sim[order]

    out = {"oracle": {pool[i] for i in order[: len(q["desc"])]},
           "fixed10": {pool[i] for i in order[:10]},
           "meansd": {pool[i] for i in order if sim[i] > sim.mean() + sim.std()}}
    if len(srt) > 2:
        cut = int(np.argmax(srt[:-1] - srt[1:])) + 1        # 최대 낙차 직후에서 자른다
    else:
        cut = 1
    out["gap"] = {pool[i] for i in order[:cut]}
    return out


def docs_from(uis, q, docs_of) -> set[str]:
    out = set(q["direct"])                # 어느 팔이든 직접 매칭은 공짜로 갖는다
    for u in uis:
        out |= docs_of.get(u, set())
    return out


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    if not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    r = tp / len(gold)
    p = tp / len(pred) if pred else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="config/bioasq_mesh.json")
    ap.add_argument("--tree", default="config/mesh_tree.json")
    ap.add_argument("--config", default="config/bioasq.yaml")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=3, help="B 의 결정론성 확인 반복 횟수")
    ap.add_argument("--out", default="results/local_eval/onto_query_bench.json")
    args = ap.parse_args()

    side, tree, docs_of = load(args.mesh, args.tree)
    qs = pick_queries(tree, docs_of, args.n, len(side))
    print(f"코퍼스 문서 {len(side):,} · 디스크립터 {len(tree):,} → 질의 {len(qs)}개 선정")
    if not qs:
        print("조건을 만족하는 상위 개념이 없다 — 기준을 완화하거나 코퍼스를 키워야 한다")
        return

    cfg = Config.load(args.config)
    llm, embed = build_llm(cfg), build_embed_model(cfg)

    rows, calls, t0 = [], 0, time.time()
    for i, q in enumerate(qs, 1):
        pool = pool_for(q, tree, docs_of)
        gold_ui, gold_doc = set(q["desc"]), set(q["gold"])

        runs = []
        for _ in range(args.repeat):
            runs.append(arm_llm(q, pool, tree, llm)); calls += 1
        b_ui = runs[0]
        stable = sum(1 for r in runs[1:] if r == runs[0]) / max(len(runs) - 1, 1)

        c_pol = arm_embed(q, pool, tree, embed)
        rows.append({
            "concept": q["name"], "ui": q["ui"],
            "n_desc": len(gold_ui), "n_pool": len(pool),
            "n_direct_doc": len(q["direct"]), "n_gold_doc": len(gold_doc),
            "A": prf(set(), gold_ui) + prf(set(q["direct"]), gold_doc),
            "B": prf(b_ui, gold_ui) + prf(docs_from(b_ui, q, docs_of), gold_doc),
            **{f"C_{k}": prf(v, gold_ui) + prf(docs_from(v, q, docs_of), gold_doc)
               for k, v in c_pol.items()},
            "C_size": {k: len(v) for k, v in c_pol.items()},
            "B_stable": stable,
        })
        if i % 10 == 0:
            print(f"  … {i}/{len(qs)}")

    def avg(arm, idx): return sum(r[arm][idx] for r in rows) / len(rows)
    print("\n" + "=" * 72)
    print("온톨로지 질의 벤치 — gold = D(온톨로지) 결과집합이라 D 는 정의상 1.00 (미보고)")
    print(f"질의 {len(rows)} · 평균 하위개념 {sum(r['n_desc'] for r in rows)/len(rows):.1f}"
          f" · 평균 gold 문서 {sum(r['n_gold_doc'] for r in rows)/len(rows):.1f}")
    print("-" * 72)
    print(f"{'팔':<22}{'개념 P':>8}{'개념 R':>8}{'개념 F1':>9}   {'문서 P':>8}{'문서 R':>8}{'문서 F1':>9}")
    for arm, lab in (("A", "A 직접매칭(확장 없음)"), ("B", "B LLM 확장"),
                     ("C_gap", "C 임베딩 gap(파라미터0)"), ("C_meansd", "C 임베딩 평균+1σ"),
                     ("C_fixed10", "C 임베딩 top-10 고정"), ("C_oracle", "C 임베딩 oracle-k*")):
        print(f"{lab:<22}" + "".join(f"{avg(arm,i):>8.3f}" for i in range(3))
              + "   " + "".join(f"{avg(arm,i):>8.3f}" for i in range(3, 6)))
    print("-" * 72)
    bstab = sum(r["B_stable"] for r in rows) / len(rows)
    print(f"B 결정론성(반복 {args.repeat}회 동일): {bstab:.3f}   (D 는 1.000 — 문자열 비교라 항상 같다)")
    print(f"LLM 호출 {calls} · 소요 {time.time()-t0:.0f}s   (D 는 0 호출)")
    print("  * oracle-k 는 **정답 개수를 아는** 조건이라 실전 불가 — 참고용으로만 둔다.")
    ksz = {k: sum(r["C_size"][k] for r in rows)/len(rows) for k in rows[0]["C_size"]}
    print("  평균 선택 개수: " + " · ".join(f"{k} {v:.1f}" for k, v in ksz.items())
          + f"  (정답 평균 {sum(r['n_desc'] for r in rows)/len(rows):.1f})")
    print("\n[사전등록 게이트] B 의 개념 recall 기준")
    br = avg("B", 1)
    verdict = ("온톨로지 실무 값어치 낮음 — LLM 이 이미 안다" if br >= 0.80 else
               "온톨로지가 실제로 필요하다" if br < 0.50 else
               "조건부 — 비용·결정론성으로 판단")
    print(f"  B recall = {br:.3f} → **{verdict}**")
    print("=" * 72)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"n_queries": len(rows), "llm_calls": calls,
               "B_recall": br, "B_stability": bstab,
               "C_policies": {k: avg(f"C_{k}", 1) for k in ("gap","meansd","fixed10","oracle")},
               "rows": rows},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
