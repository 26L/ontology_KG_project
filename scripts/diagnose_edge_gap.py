"""미연결 gold 관계의 원인 분해 — 온톨로지 처방 전 진단(DESIGN 「온톨로지 확장」).

왜 필요한가: eval_extraction.py 는 "엣지 recall 0.240 · 도달가능 0.715" 까지만 말한다.
그 격차(약 48%p)의 **원인**을 모르면 처방(타입 스키마·온톨로지)이 과녁을 빗나간다.
타입 제약은 라벨·정합성을 고치지, LLM 이 관계를 **적게 뽑는 문제**는 못 고친다.

분해 축(문서 단위 — gold 는 문서 내부 관계라 전역 병합은 교차문서 오탐을 만든다):
  D1 엔티티 미포착   — head/tail 중 하나라도 못 잡음        → 엔티티 추출 문제
  D2 표면형 불일치   — 엣지는 있으나 이름 표기가 gold 별칭과 어긋남 → 엔티티 해소 문제
  D3 관계 미추출     — 양끝 다 잡고 이름도 맞는데 엣지가 없음 → **추출 물량/재현율 문제**
그리고 D3 를 가르는 근거로 **원시 LLM 출력(추출 캐시)** 을 직접 읽어, 그래프 구축 과정에서
유실된 것인지 애초에 안 뽑힌 것인지 구분한다.

부가: 관계 라벨 정확도(연결된 쌍에 한해) — 온톨로지가 직격하는 지표의 현재값.

입력: --graph persist_dir / --gold gold KG / --cache 추출 캐시 jsonl
출력: 없음(진단표 stdout)

사용: .venv/bin/python scripts/diagnose_edge_gap.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ragbench.methods.graphrag_e2b import _cache_key, normalize_name  # noqa: E402


def norm(s: str) -> str:
    """엔티티 이름 정규화 — eval_extraction.py 와 동일 규칙(수치 비교 정합성).

    유니코드 폴딩 포함: ASCII 만 남기면 `Fernández`→`fern ndez` 로 쪼개져 gold 의 ASCII
    표기와 못 맞는다(채점기 결함). NFKD 분해 후 결합문자를 떼어 접는다.
    """
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", s.lower())).strip()


def toks(s: str) -> frozenset:
    """정규화 이름의 토큰집합 — 표면형 부분매칭(‘Obama’⊂‘Barack Obama’) 판정용."""
    return frozenset(t for t in norm(s).split() if len(t) > 1)


def load_docs(persist: str) -> dict[str, str]:
    """docstore 에서 {파일명: 추출기가 본 텍스트}.

    추출기는 원문이 아니라 `get_content(MetadataMode.LLM)[:4000]` 을 해싱하므로,
    캐시 키를 맞추려면 동일하게 재현해야 한다. 문서당 1청크 전제도 여기서 검증.
    """
    from llama_index.core.schema import MetadataMode
    from llama_index.core.storage.docstore import SimpleDocumentStore

    ds = SimpleDocumentStore.from_persist_dir(persist)
    out: dict[str, str] = {}
    for node in ds.docs.values():
        fname = node.metadata.get("file_name")
        if fname is None:
            continue
        if fname in out:
            raise SystemExit(f"문서 {fname} 이 여러 청크로 쪼개짐 — 이 진단은 문서당 1청크 전제")
        out[fname] = node.get_content(metadata_mode=MetadataMode.LLM)[:4000]
    return out


def load_cache(path: str) -> dict[str, tuple[list, list]]:
    """추출 캐시 jsonl → {chunk key: (엔티티, 관계)}. 원시 LLM 출력(정규화 전)."""
    cache: dict[str, tuple[list, list]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cache[rec["k"]] = (rec.get("e", []), rec.get("r", []))
    return cache


def main() -> None:
    """gold 관계를 D1/D2/D3 로 분해하고 라벨 정확도를 함께 보고한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="storage_docred/graphrag_e2b")
    ap.add_argument("--gold", default="config/docred_gold.json")
    ap.add_argument("--cache", default="storage_docred/graphrag_e2b_extract.jsonl")
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    texts = load_docs(args.graph)
    cache = load_cache(args.cache)

    # ── 문서 단위 집계 ────────────────────────────────────────────────
    n_rel = n_d1 = n_d2 = n_d3 = n_ok = 0
    n_ext_rel = n_gold_rel_doc = 0
    n_ext_ent = n_gold_ent = 0
    lab_exact = lab_loose = 0
    missing_docs = 0
    ent_hit_t: Counter = Counter()   # gold 타입별 포착
    ent_miss_t: Counter = Counter()  # gold 타입별 누락
    ext_types: Counter = Counter()   # LLM 이 실제로 붙인 타입

    for fname, g in gold.items():
        text = texts.get(fname)
        if text is None:
            missing_docs += 1
            continue
        # 이 문서의 원시 추출 결과(그래프가 아니라 LLM 출력 자체)
        ents_raw, rels_raw = cache.get(_cache_key(text), ([], []))
        n_ext_rel += len(rels_raw)
        n_gold_rel_doc += len(g["relations"])

        # 이 문서에서 만들어진 노드 이름집합 + 무방향 엣지 + 방향·라벨 엣지
        node_names = {norm(normalize_name(e[0])) for e in ents_raw}
        node_names |= {norm(normalize_name(r[0])) for r in rels_raw}
        node_names |= {norm(normalize_name(r[2])) for r in rels_raw}
        node_names.discard("")
        edges: set[frozenset] = set()
        labeled: dict[frozenset, list[str]] = {}
        for s, lab, t in rels_raw:
            a, b = norm(normalize_name(s)), norm(normalize_name(t))
            if a and b and a != b:
                key = frozenset((a, b))
                edges.add(key)
                labeled.setdefault(key, []).append(lab)

        # gold 엔티티 이름 → 별칭 정규화집합 (+ 타입별 포착/누락 집계)
        n_ext_ent += len(ents_raw)
        for e in ents_raw:
            ext_types[e[1]] += 1
        alias = {}
        for e in g["entities"]:
            n_gold_ent += 1
            al = {norm(x) for x in (set(e.get("aliases") or []) | {e["name"]})} - {""}
            alias[e["name"]] = al
            (ent_hit_t if (al & node_names) else ent_miss_t)[e["type"]] += 1

        for r in g["relations"]:
            n_rel += 1
            ah, at = alias.get(r["h"], set()), alias.get(r["t"], set())
            hit_h, hit_t = ah & node_names, at & node_names
            if not hit_h or not hit_t:
                n_d1 += 1
                continue
            if any(frozenset((a, b)) in edges for a in hit_h for b in hit_t):
                n_ok += 1
                labs = [l for a in hit_h for b in hit_t
                        for l in labeled.get(frozenset((a, b)), [])]
                # 라벨은 P-ID(온톨로지 추출기)로도, 라벨명(자유형 추출기)으로도 맞을 수 있다
                want = {norm(r["r"]), norm(r.get("r_name", r["r"]))} - {""}
                got = {norm(l) for l in labs}
                if got & want:
                    lab_exact += 1
                elif any(w and (w in x or x in w) for x in got for w in want):
                    lab_loose += 1
                continue
            # 양끝 다 잡았는데 엣지 없음 → 표면형(부분매칭) 으로 구제되나?
            th = frozenset().union(*[toks(a) for a in ah]) if ah else frozenset()
            tt = frozenset().union(*[toks(a) for a in at]) if at else frozenset()
            rescued = False
            for e in edges:
                a, b = tuple(e)
                ta, tb = toks(a), toks(b)
                if ((ta & th and tb & tt) or (ta & tt and tb & th)) and ta and tb:
                    rescued = True
                    break
            if rescued:
                n_d2 += 1
            else:
                n_d3 += 1

    def pct(x: int) -> str:
        return f"{x / n_rel:.3f}" if n_rel else "-"

    print(f"문서 {len(gold)}개 (본문 못 찾음 {missing_docs}) · gold 관계 {n_rel}")
    print(f"추출 물량: gold {n_gold_rel_doc} 관계 vs LLM 추출 {n_ext_rel} 관계 "
          f"(비율 {n_ext_rel / n_gold_rel_doc:.2f})" if n_gold_rel_doc else "")
    print("-" * 60)
    print(f"연결됨(문서단위)      : {pct(n_ok)}  ({n_ok}/{n_rel})")
    print(f"D1 엔티티 미포착      : {pct(n_d1)}  ({n_d1}/{n_rel})")
    print(f"D2 표면형 불일치      : {pct(n_d2)}  ({n_d2}/{n_rel})   ← 엔티티 해소로 구제 가능")
    print(f"D3 관계 미추출        : {pct(n_d3)}  ({n_d3}/{n_rel})   ← 추출 물량/재현율 문제")
    print("-" * 60)
    if n_ok:
        print(f"라벨 정확(연결된 쌍 중): 정확일치 {lab_exact / n_ok:.3f} · "
              f"부분일치 {lab_loose / n_ok:.3f}  (n={n_ok})")

    # ── D1 을 gold 타입별로 분해 — 어느 클래스를 못 잡는지가 처방을 가른다 ──
    print("-" * 60)
    print(f"엔티티: gold {n_gold_ent} vs LLM 추출 {n_ext_ent} (비율 {n_ext_ent / n_gold_ent:.2f})")
    print(f"{'gold타입':<8}{'총수':>7}{'포착':>7}{'놓침':>7}{'recall':>9}")
    for t in sorted(set(ent_hit_t) | set(ent_miss_t),
                    key=lambda x: -(ent_hit_t[x] + ent_miss_t[x])):
        tot = ent_hit_t[t] + ent_miss_t[t]
        print(f"{t:<8}{tot:>7}{ent_hit_t[t]:>7}{ent_miss_t[t]:>7}{ent_hit_t[t] / tot:>9.3f}")
    print(f"LLM 이 붙인 타입: {dict(ext_types.most_common())}")
    print("-" * 60)
    print("해석: D3 가 지배적이면 타입 제약만으로는 못 고친다 — LLM 이 관계를 **적게** 뽑는 문제라")
    print("      후보쌍 열거형(제약된 분류) 설계가 필요하다. D2 가 크면 엔티티 해소가 먼저다.")
    print("      gold 타입 recall 이 특정 클래스에서만 무너지면 추출 타입 풀 정렬이 직접 처방이다.")


if __name__ == "__main__":
    main()
