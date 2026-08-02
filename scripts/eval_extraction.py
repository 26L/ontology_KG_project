"""그래프 추출 품질 채점 — 우리 그래프를 Re-DocRED gold KG 와 대조 (온톨로지 선행 6).

무엇을 재나: 우리 그래프 기법이 **문서의 정답 엔티티·연결을 재현하나**. §10.1 진단
("엔티티 이름만·연결 없음")을 gold 로 정량화한다.

★ 지표 선택 — recall 중심이되 **F1 도 낸다(2026-08-02 정정)**:
  원래 이 스크립트는 "DocRED gold 는 비망라적이라 precision 이 구조적으로 불공정"이라며
  precision 을 생략했다. 그런데 **우리가 쓰는 건 Re-DocRED** — false negative 를 고치려고
  재주석한 판이다. 원 DocRED 시절 전제를 그대로 물려받은 것이었다.
  공개 문헌은 F1 으로 보고하므로(**지도학습 SOTA ~0.78 · GPT-5-mini zero-shot 0.186 ·
  GPT-3.5 zero-shot 0.067**) 외부 비교를 하려면 F1 이 필요하다. precision 은 여전히
  하한으로 읽되(gold 밖 엔티티가 낀 트리플은 분모에서 제외), F1 은 문헌과 같은 자다.

지표:
  · 엔티티 recall — gold 엔티티(별칭 포함) 중 우리 노드에 나타난 비율
  · 엣지 recall(무라벨·무방향) — gold 관계쌍 중 우리 그래프가 두 엔티티를 연결한 비율
  · 엣지 도달가능(both endpoints 잡음) vs 실제연결 분해 — 엔티티 누락 탓인지 엣지 누락 탓인지

비교는 **코퍼스 단위 집합 대조**(그래프가 전 문서를 한 그래프로 병합하므로).

★ 온톨로지 트랙 확장 지표 — 무라벨 엣지 recall 은 너무 관대해 온톨로지 이득을 못 잰다:
  · 라벨 정확 recall — 연결에 더해 **관계 라벨(P-ID)까지** 맞아야 정답. 온톨로지의 직격 지표
  · 방향 정확 recall — gold 는 head→tail 유방향인데 기존 지표는 무방향
  · 타입 적합성 위반율 — 추출 트리플이 T-Box 의 도메인/레인지를 어기는 비율
  · spurious 비율 — 양끝이 gold 엔티티인데 gold 에 없는 엣지(제약이 recall 을 깎는 부작용 감시)

사용: .venv/bin/python scripts/eval_extraction.py --graph storage_docred/graphrag_e2b
      .venv/bin/python scripts/eval_extraction.py --tbox config/docred_tbox.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from llama_index.core.graph_stores import SimplePropertyGraphStore

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ragbench.onto import norm  # 정규화는 단일 정의(ragbench/onto/tbox.py)



def load_our_graph(persist: str):
    """우리 그래프에서 엔티티·엣지를 여러 해상도로 읽는다(무방향/유방향/라벨/타입).

    입력: persist — persist_dir
    출력: (엔티티 정규화이름 집합,
           {frozenset({src,tgt})} 무방향 엣지,
           {(src,tgt): {라벨,…}} 유방향 라벨 엣지,
           {엔티티: 타입라벨} 노드 타입)
    """
    pg = SimplePropertyGraphStore.from_persist_dir(persist)
    ents, node_type = set(), {}
    for n in pg.get():
        name = norm(getattr(n, "name", "") or "")
        if name:
            ents.add(name)
            node_type[name] = getattr(n, "label", "") or ""
    edges: set[frozenset] = set()
    directed: dict[tuple[str, str], set[str]] = {}
    for rel in pg.graph.relations.values():
        a, b = norm(rel.source_id), norm(rel.target_id)
        if a and b and a != b:
            edges.add(frozenset((a, b)))
            directed.setdefault((a, b), set()).add(rel.label or "")
    return ents, edges, directed, node_type


def gold_as_pred(gold_path: str):
    """★ 상한(sanity ceiling) 테스트 — gold 를 그대로 '예측'으로 만든다.

    왜 필요한가: 이 스크립트는 **우리가 만든 자**다. 완벽한 예측을 넣으면 만점(1.000)이
    나와야 하고, **안 나오면 그 손실만큼 모든 실측치가 깎여 있다**는 뜻이다. 실제로
    2026-08-02 이 테스트로 precision 상한 **0.611**(F1 0.758)이 드러났다 —
    precision 이 전역 표면형→gold-id 표를 `setdefault` 로 만들어, 같은 문자열이 다른
    문서에서 다른 엔티티일 때 **정답을 맞혀도 오답**으로 세고 있었다(gold 엔티티의 27.8%
    가 그 충돌 대상). recall 축은 무사했다. 상세: DESIGN §(17).

    "채점기부터 의심하라"를 세 번 배운 뒤 상시 검사로 남긴다. 회귀 시 즉시 드러난다.

    입력: gold_path — gold KG JSON
    출력: load_our_graph 와 같은 4-튜플(엔티티/무방향엣지/유방향라벨엣지/노드타입)
    """
    gold = json.load(open(gold_path, encoding="utf-8"))
    ents, node_type = set(), {}
    edges: set[frozenset] = set()
    directed: dict[tuple[str, str], set[str]] = {}
    for doc in gold.values():
        for e in doc["entities"]:
            n = norm(e["name"])
            if n:
                ents.add(n)
                node_type[n] = e.get("type", "")
        for r in doc["relations"]:
            a, b = norm(r["h"]), norm(r["t"])
            if a and b and a != b:
                edges.add(frozenset((a, b)))
                directed.setdefault((a, b), set()).add(r["r"])
    return ents, edges, directed, node_type


def load_gold(path: str) -> tuple[list[set[str]], list[tuple[int, int]], list[str]]:
    """gold KG 를 엔티티(별칭집합 리스트) + 관계(엔티티 인덱스쌍)로 코퍼스 단위 병합.

    각 gold 엔티티는 canonical id(전역 인덱스)로, 별칭 정규화 집합을 갖는다. 관계는
    (head_id, tail_id). 문서마다 vertexSet 인덱스가 리셋되므로 전역 오프셋으로 병합.

    출력: (엔티티별 별칭정규화집합 리스트, 관계쌍 리스트, 관계 P-ID 리스트,
           엔티티별 gold 타입 리스트)
    """
    gold = json.load(open(path, encoding="utf-8"))
    ent_aliases: list[set[str]] = []
    ent_types: list[str] = []
    rels: list[tuple[int, int]] = []
    rel_pids: list[str] = []
    for doc in gold.values():
        base = len(ent_aliases)
        for e in doc["entities"]:
            names = set(e.get("aliases") or []) | {e["name"]}
            ent_aliases.append({norm(x) for x in names} - {""})
            ent_types.append(e.get("type", ""))
        # 관계는 canonical 이름으로 저장돼 있으니, 이름→로컬인덱스 매핑으로 되짚음
        name2local = {e["name"]: i for i, e in enumerate(doc["entities"])}
        for r in doc["relations"]:
            h, t = name2local.get(r["h"]), name2local.get(r["t"])
            if h is not None and t is not None:
                rels.append((base + h, base + t))
                rel_pids.append(r["r"])
    return ent_aliases, rels, rel_pids, ent_types


def main() -> None:
    """우리 그래프 vs gold KG 의 엔티티·엣지 recall 을 출력한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred/graphrag_e2b")
    ap.add_argument("--gold", default="config/docred_gold.json")
    ap.add_argument("--rel-info", default="config/docred_rel_info.json",
                    help="P-ID→라벨. 우리 라벨이 P-ID 든 이름이든 맞히게 양쪽 허용")
    ap.add_argument("--tbox", default=None,
                    help="T-Box JSON. 주면 타입 적합성 위반율을 함께 산출")
    ap.add_argument("--owl", default=None,
                    help="subsumption 닫힘 JSON(build_docred_owl.py). 주면 추론 적용 라벨 recall 추가")
    ap.add_argument("--gold-as-pred", action="store_true",
                    help="★ 상한 테스트 — gold 를 예측으로 넣는다. R/F1 이 1.000 이 아니면 "
                         "이 채점기가 완벽한 예측조차 깎고 있다는 뜻(현재 알려진 상한 F1=0.758, DESIGN §(17))")
    args = ap.parse_args()

    # {하위 P-ID: {상위 P-ID…}} — 형식 온톨로지의 값어치를 재는 데 쓴다
    subsum: dict[str, set[str]] = {}
    if args.owl and os.path.exists(args.owl):
        subsum = {k: set(v) for k, v in json.load(open(args.owl, encoding="utf-8")).items()}

    if args.gold_as_pred:
        our_ents, our_edges, our_dir, our_type = gold_as_pred(args.gold)
    else:
        our_ents, our_edges, our_dir, our_type = load_our_graph(args.graph)
    gold_ents, gold_rels, gold_pids, gold_types = load_gold(args.gold)

    rel2name: dict[str, str] = {}
    if os.path.exists(args.rel_info):
        rel2name = json.load(open(args.rel_info, encoding="utf-8"))

    # 엔티티: gold 엔티티가 우리 노드집합에 별칭 하나라도 걸리면 hit
    ent_hit = [bool(al & our_ents) for al in gold_ents]
    ent_recall = sum(ent_hit) / len(gold_ents) if gold_ents else 0.0

    # 엣지: gold 관계쌍의 두 엔티티가 (a) 둘 다 우리 노드에 있고 (b) 우리 엣지로 연결됐나
    reachable = connected = directed_ok = labeled_ok = 0
    sub_ok = both_ok = 0  # subsumption 적용(예측이 더 구체적 / 양방향)
    for (h, t), pid in zip(gold_rels, gold_pids):
        if not (ent_hit[h] and ent_hit[t]):
            continue
        reachable += 1
        # h/t 의 별칭 중 우리 엣지에 실제로 연결된 쌍이 있나
        hit_h = gold_ents[h] & our_ents
        hit_t = gold_ents[t] & our_ents
        if not any(frozenset((a, b)) in our_edges for a in hit_h for b in hit_t):
            continue
        connected += 1
        # 방향: gold 는 head→tail. 우리 유방향 엣지가 같은 방향인가
        labs = {l for a in hit_h for b in hit_t for l in our_dir.get((a, b), ())}
        if labs:
            directed_ok += 1
        # 라벨: P-ID 그대로거나 rel_info 의 라벨명과 일치하면 정답
        want = {norm(pid), norm(rel2name.get(pid, pid))} - {""}
        got_n = {norm(l) for l in labs}
        exact = bool(got_n & want)
        if exact:
            labeled_ok += 1
        if subsum:
            # 예측 P-ID 를 원형으로 복원(라벨명으로 맞힌 경우 포함)
            name2pid = {norm(v): k for k, v in rel2name.items()}
            preds = {l.strip().upper() if l.strip().upper() in rel2name else
                     name2pid.get(norm(l), "") for l in labs} - {""}
            # ① 예측이 gold 의 하위(더 구체적) → 정답 인정
            sub = exact or any(pid in subsum.get(p, ()) for p in preds)
            # ② 반대 방향(예측이 더 일반적)까지 인정 — 과소특정이라 참고용
            both = sub or any(p in subsum.get(pid, ()) for p in preds)
            sub_ok += int(sub)
            both_ok += int(both)
    n_rel = len(gold_rels)

    def rate(x: int) -> str:
        return f"{x / n_rel:.3f}  ({x}/{n_rel})" if n_rel else "-"

    print(f"우리 그래프: 엔티티 {len(our_ents)} · 무방향 엣지 {len(our_edges)}")
    print(f"gold: 엔티티 {len(gold_ents)} · 관계 {n_rel}")
    print("-" * 52)
    print(f"엔티티 recall(전역·과대) : {ent_recall:.3f}  ({sum(ent_hit)}/{len(gold_ents)})")
    print(f"엣지 도달가능(양끝잡음) : {rate(reachable)}")
    print(f"엣지 recall(무라벨·무방향): {rate(connected)}")
    print(f"엣지 recall(+방향)      : {rate(directed_ok)}")
    print(f"엣지 recall(+방향+라벨) : {rate(labeled_ok)}   ← 온톨로지 직격 지표")
    if subsum:
        print(f"  +subsumption(예측이 하위): {rate(sub_ok)}   ← 형식 온톨로지(추론) 적용")
        print(f"  +subsumption(양방향·참고) : {rate(both_ok)}")
    print("-" * 52)

    # ── 외부 비교용 precision/F1 (라벨·방향 포함) ──────────────────────
    # ★ 왜 precision 을 내나: 이 스크립트는 원래 "DocRED gold 는 비망라적이라 precision 이
    # 불공정"이라 생략했는데, **우리가 쓰는 건 Re-DocRED**(false negative 를 고치려 재주석한 판)다.
    # 원 DocRED 시절 전제를 물려받은 것이었다. 공개 문헌은 F1 으로 보고하므로(지도학습 SOTA
    # ~77.8, GPT-3.5 zero-shot 6.68, GPT-5-mini 18.6) 비교하려면 F1 이 필요하다.
    alias2gid: dict[str, int] = {}
    for gid, al in enumerate(gold_ents):
        for a in al:
            alias2gid.setdefault(a, gid)
    gold_triples = {(h, t, pid) for (h, t), pid in zip(gold_rels, gold_pids)}
    name2pid = {norm(v): k for k, v in rel2name.items()}
    pred, pred_hit = 0, 0
    for (a, b), labs in our_dir.items():
        ga, gb = alias2gid.get(a), alias2gid.get(b)
        for l in labs:
            lp = l.strip().upper()
            if not re.fullmatch(r"P\d+", lp):      # P-ID 로 해석 안 되면 gold 와 대조 불가
                lp = name2pid.get(norm(l), "")
            if not lp:
                pred += 1                          # 자유 서술형 라벨 → 오답으로 계산(관대하지 않게)
                continue
            if ga is None or gb is None:
                continue                           # gold 밖 엔티티는 정오 판정 불가 → 분모 제외
            pred += 1
            if (ga, gb, lp) in gold_triples:
                pred_hit += 1
    prec = pred_hit / pred if pred else 0.0
    rec_lab = labeled_ok / n_rel if n_rel else 0.0
    f1 = 2 * prec * rec_lab / (prec + rec_lab) if prec + rec_lab else 0.0
    print(f"라벨·방향 P/R/F1(외부 비교용): P={prec:.3f} R={rec_lab:.3f} **F1={f1:.3f}**")
    print(f"  참고 공개수치 — 지도학습 SOTA ~0.78 · GPT-5-mini zero-shot 0.186 · GPT-3.5 0.067")
    print("-" * 52)

    # ── spurious: 양끝이 gold 엔티티인데 gold 에 없는 엣지(판정 가능한 것만) ──
    gold_pairs = {frozenset((h, t)) for h, t in gold_rels}
    judgeable = spurious = 0
    for e in our_edges:
        a, b = tuple(e)
        ga, gb = alias2gid.get(a), alias2gid.get(b)
        if ga is None or gb is None or ga == gb:
            continue  # gold 밖 엔티티가 끼면 정오 판정 불가(gold 비망라)
        judgeable += 1
        if frozenset((ga, gb)) not in gold_pairs:
            spurious += 1
    if judgeable:
        print(f"spurious 비율           : {spurious / judgeable:.3f}  ({spurious}/{judgeable} "
              f"판정가능 엣지 중)  ← 제약의 부작용 감시")

    # ── 타입 적합성: 우리 트리플이 T-Box 도메인/레인지를 지키나 ──
    if args.tbox:
        tbox = json.load(open(args.tbox, encoding="utf-8"))
        allowed = tbox["allowed_by_pair"]
        classes = set(tbox["classes"])
        checked = violated = 0
        for (a, b), labs in our_dir.items():
            ta, tb = our_type.get(a, ""), our_type.get(b, "")
            if ta not in classes or tb not in classes:
                continue  # 타입 어휘가 T-Box 밖 → 적합성 판정 대상 아님
            ok_here = set(allowed.get(f"{ta}|{tb}", []))
            for l in labs:
                checked += 1
                if l not in ok_here:
                    violated += 1
        if checked:
            print(f"타입 적합성 위반율      : {violated / checked:.3f}  ({violated}/{checked})")
        else:
            print("타입 적합성 위반율      : 적용 불가 — 노드 타입이 T-Box 클래스 어휘가 아님"
                  f" (예: {sorted(set(our_type.values()))[:6]})")
    print("-" * 52)
    print("해석: 무라벨 recall 은 '아무 엣지나 있으면 정답'이라 관대하다. +방향+라벨 이 실질값이며")
    print("      온톨로지(허용 P-ID 제약)가 직접 올려야 하는 지표다. precision 은 gold 비망라라 생략.")
    print("⚠️ 전역 병합 주의: 이 대조는 **코퍼스 단위 집합**이라 문서 A 의 노드가 문서 B 의 gold 를")
    print("   맞힌 것으로 센다(gold 별칭 8.9% 가 2개 이상 엔티티에 공유 — 'two'·'american' 등).")
    print("   엔티티 recall 은 실측 +0.03~0.06 과대계상. **문서 단위 실제값은**")
    print("   `scripts/diagnose_edge_gap.py` 의 gold 타입별 표를 볼 것. spurious 도 같은 이유로 상한값.")


if __name__ == "__main__":
    main()
