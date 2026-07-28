"""judge 신뢰도 검증 — 사람 라벨과 LLM-judge 의 일치도(정확도·Cohen's κ)를 잰다.

왜 필요한가: judge 는 이 벤치마크의 **주력 지표**(§6.0)인데 사람 대조가 한 번도 없다.
자(尺)가 검증되지 않으면 그 위에 쌓은 모든 결론이 흔들린다. §10.5 에서 약judge 가
결론을 통째로 뒤집은 전례가 있어 더더욱 필요하다.

표본 설계(중요) — 무작위 50문항으론 부족하다:
  · **답변 문항만**(--answered-only): NO_ANSWER 는 사실 불일치라 judge 가 거의 자동 0.
    judge 의 판단력이 아니라 결정론적 규칙이므로 검증 가치가 없다 → 제외.
  · **judge=1/0 균형**(--balance): 답변 문항은 judge=1 이 압도적(≈245:36)이라
    그대로 뽑으면 judge=0 의 신뢰도를 못 잰다 → 절반씩 강제 표집.
  · **전 기법 풀**(--pool): 헤드라인이 그래프 vs 평면 비교이므로 judge 가 특정 기법
    답변에 편향됐는지 보려면 5기법 답변을 섞어 뽑아야 한다.

2단계로 쓴다.
  1) sample — 결과 파일에서 문항을 뽑아 채점용 시트(YAML)를 만든다. judge 판정은
     **숨긴다**(보고 채점하면 앵커링으로 일치도가 부풀려진다).
  2) score — 사람이 human 칸을 채운 시트를 읽어 정확도·κ·불일치 목록을 낸다.

사용:
  .venv/bin/python scripts/judge_validation.py sample --n 50           # 5기법 풀·균형·답변만
  # → judge_labels.yaml 의 human: null 을 1/0 으로 채운 뒤
  .venv/bin/python scripts/judge_validation.py score --sheet judge_labels.yaml
"""
from __future__ import annotations

import argparse
import json
import random

import yaml

_METHODS = ["standard", "hybrid", "bm25", "graphrag_e2b", "hipporag"]
_PATTERN = "results/local_eval/{}_hotpot400.json"


def _is_no_answer(answer: str) -> bool:
    """답변이 기권(NO_ANSWER)인지. 앞뒤 공백·대소문자 무시, 선행 일치로 관대하게 판정."""
    return str(answer).strip().upper().startswith("NO_ANSWER")


def _load_pool(methods: list[str], pattern: str, answered_only: bool) -> list[dict]:
    """여러 기법 결과에서 (기법·인덱스·질문·답변·judge) 항목을 모아 하나의 풀로 만든다.

    입력: methods — 기법명 목록 / pattern — 결과경로 템플릿 / answered_only — 기권 제외 여부
    출력: 각 항목 dict(src·i·question·answer·judge). judge 가 None 이면 채점불가라 제외.
    """
    pool: list[dict] = []
    for m in methods:
        rows = json.load(open(pattern.format(m), encoding="utf-8"))["report"]["per_item"]
        for i, r in enumerate(rows):
            if r.get("judge_correct") is None:
                continue
            if answered_only and _is_no_answer(r.get("answer", "")):
                continue
            pool.append(
                {"src": m, "i": i, "question": r["question"],
                 "answer": r["answer"], "judge": int(r["judge_correct"])}
            )
    return pool


def cmd_sample(args: argparse.Namespace) -> None:
    """결과 파일들에서 문항을 뽑아 사람 채점용 시트를 쓴다.

    judge 판정은 시트에 넣지 않는다(앵커링 방지). 대신 각 항목에 원본 기법(src)·인덱스(i)를
    남겨 score 단계에서 원본 파일의 judge 값과 대조한다.

    입력: args — pool/pattern/n/balance/answered_only/eval_set/seed/out
    출력: 없음(YAML 시트 파일 생성)
    """
    methods = args.pool.split(",") if args.pool else _METHODS
    rng = random.Random(args.seed)
    pool = _load_pool(methods, args.pattern, args.answered_only)
    # (질문,답변) 중복 제거 — 같은 질문에 동일 답변이 여러 기법에서 나오면 한 번만
    seen: set[tuple[str, str]] = set()
    uniq = []
    for it in pool:
        key = (it["question"], it["answer"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(it)

    if args.balance:
        pos = [it for it in uniq if it["judge"] == 1]
        neg = [it for it in uniq if it["judge"] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = args.n // 2
        picked = pos[:half] + neg[: args.n - half]
        rng.shuffle(picked)
    else:
        rng.shuffle(uniq)
        picked = uniq[: args.n]

    # 참조 정답은 결과 JSON 에 없으므로 평가셋에서 질문으로 join
    ref = {
        it["question"]: it.get("reference_answer")
        for it in yaml.safe_load(open(args.eval_set, encoding="utf-8"))
    }

    sheet = {
        "pool": methods,
        "pattern": args.pattern,
        "seed": args.seed,
        "balance": args.balance,
        "answered_only": args.answered_only,
        "instruction": (
            "각 항목의 human 을 1(모델 답변이 참조 정답과 핵심 사실이 일치) 또는 0 으로 채운다. "
            "판단이 불가능하면 null 로 두면 집계에서 제외된다. "
            "★ 이 시트는 답변한 문항만 담았다(기권 NO_ANSWER 은 사실 불일치라 자동 0 이므로 제외). "
            "★ judge=1 과 judge=0 을 절반씩 섞어 뽑았다(자연 분포 아님 — judge 의 양방향 정확도를 재기 위함). "
            "★ judge 판정은 일부러 넣지 않았다(보고 채점하면 앵커링으로 일치도가 부풀려진다)."
        ),
        "items": [
            {
                "src": it["src"],
                "i": it["i"],
                "question": it["question"],
                "reference": ref.get(it["question"]),
                "answer": it["answer"],
                "human": None,
            }
            for it in picked
        ],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(sheet, f, allow_unicode=True, sort_keys=False)
    npos = sum(1 for it in picked if it["judge"] == 1)
    print(f"채점 시트 {len(picked)}문항 → {args.out}  (judge1={npos}/judge0={len(picked)-npos})")
    print("human 칸을 1/0 으로 채운 뒤: python scripts/judge_validation.py score")


def cohens_kappa(a: list[int], b: list[int]) -> float:
    """두 이진 라벨열의 Cohen's κ — 우연 일치를 보정한 일치도.

    입력: a, b — 같은 길이의 0/1 라벨
    출력: κ (1=완전일치, 0=우연 수준). 기대일치가 1이면 1.0 반환
    """
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def cmd_score(args: argparse.Namespace) -> None:
    """채워진 시트를 읽어 judge 와 사람 라벨의 정확도·κ·양방향 일치·불일치를 출력한다.

    각 항목의 src(기법)·i(인덱스)로 원본 결과의 judge_correct 를 찾아 사람 라벨과 대조한다.

    입력: args.sheet — human 이 채워진 YAML
    출력: 없음(일치도 지표와 불일치 문항을 stdout 에 출력)
    """
    sheet = yaml.safe_load(open(args.sheet, encoding="utf-8"))
    pattern = sheet.get("pattern", _PATTERN)
    cache: dict[str, list] = {}

    def judge_of(it: dict) -> int | None:
        """항목의 원본 파일에서 judge_correct 를 읽는다(기법별 파일 캐시)."""
        src = it["src"]
        if src not in cache:
            cache[src] = json.load(open(pattern.format(src), encoding="utf-8"))["report"]["per_item"]
        jc = cache[src][it["i"]].get("judge_correct")
        return None if jc is None else int(jc)

    pairs = []
    for it in sheet["items"]:
        if it["human"] is None:
            continue
        j = judge_of(it)
        if j is None:
            continue
        pairs.append((int(it["human"]), j, it))
    if not pairs:
        print("채점된 항목이 없습니다. human 칸을 1/0 으로 채우세요.")
        return

    human = [p[0] for p in pairs]
    judge = [p[1] for p in pairs]
    n = len(pairs)
    agree = sum(1 for h, j in zip(human, judge) if h == j)
    fp = sum(1 for h, j in zip(human, judge) if j == 1 and h == 0)  # judge 관대(사람은 오답이라는데 judge 1)
    fn = sum(1 for h, j in zip(human, judge) if j == 0 and h == 1)  # judge 엄격(사람은 정답이라는데 judge 0)
    # 양방향: judge=1 부분집합에서의 일치(정밀도), judge=0 부분집합에서의 일치(특이도)
    j1 = [(h, j) for h, j in zip(human, judge) if j == 1]
    j0 = [(h, j) for h, j in zip(human, judge) if j == 0]
    acc_j1 = sum(1 for h, j in j1 if h == j) / len(j1) if j1 else float("nan")
    acc_j0 = sum(1 for h, j in j0 if h == j) / len(j0) if j0 else float("nan")

    print(f"n={n} · 사람 정답률={sum(human)/n:.3f} · judge 정답률={sum(judge)/n:.3f}")
    print(f"일치율={agree/n:.3f} · Cohen's κ={cohens_kappa(human, judge):.3f}")
    print(f"judge=1 문항 일치={acc_j1:.3f}(n={len(j1)}) · judge=0 문항 일치={acc_j0:.3f}(n={len(j0)})")
    print(f"judge 과대(사람0·judge1)={fp} · judge 과소(사람1·judge0)={fn}")

    print("\n--- 불일치 문항 ---")
    for h, j, it in pairs:
        if h != j:
            print(f"[{it['src']}] [사람{h}/judge{j}] Q: {it['question'][:66]}")
            print(f"    정답: {it['reference']}  ← 답변: {str(it['answer'])[:60]}")


def main() -> None:
    """sample / score 서브커맨드를 파싱해 실행한다."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="사람 채점용 시트 생성(5기법 풀·균형·답변만)")
    s.add_argument("--pool", default="", help="쉼표구분 기법명(기본: 5기법 전체)")
    s.add_argument("--pattern", default=_PATTERN, help="결과경로 템플릿({}=기법명)")
    s.add_argument("--eval-set", default="config/eval_hotpot400.yaml")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--balance", action=argparse.BooleanOptionalAction, default=True,
                   help="judge=1/0 절반씩(기본 켬)")
    s.add_argument("--answered-only", action=argparse.BooleanOptionalAction, default=True,
                   help="기권(NO_ANSWER) 제외(기본 켬)")
    s.add_argument("--out", default="judge_labels.yaml")
    s.set_defaults(func=cmd_sample)

    c = sub.add_parser("score", help="채워진 시트로 일치도 산출")
    c.add_argument("--sheet", default="judge_labels.yaml")
    c.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
