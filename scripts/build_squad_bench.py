"""SQuAD v1.1(공개 단일홉 벤치) 코퍼스 + 평가셋 생성 — HotpotQA 빌더의 단일사실 짝.

왜 필요한가: 지금 공개벤치는 HotpotQA 하나뿐인데 **설계상 전부 2홉 다중홉**이다.
"그래프는 단일사실 질의엔 이득이 없다"(§10.8 질문-그래프 정렬 가설)를 검증하려면
**순수 단일홉** 축이 필요하다. SQuAD 는 답이 한 문단 안에 있는 단일문단 독해라
가장 깨끗한 핀포인트 대조축이다(HotpotQA 다중홉 ↔ SQuAD 단일홉).

빌더 구조는 [build_hotpot_bench.py] 와 동일 — 데이터셋과 gold 로직만 교체.
차이점:
  · 코퍼스 단위가 문단이라 doc_name 을 (제목+문단해시)로 만든다(제목당 문단 여럿).
  · gold 는 그 질문의 context 문단 1개(단일홉).
  · 재현성: 시드 셔플 후 앞 n개를 슬라이스 → n=100 은 n=400 의 부분집합(nested).
    (HotpotQA 는 순차 슬라이스였으나 SQuAD 검증셋은 문서순 정렬이라 앞부분만 뽑으면
     주제가 편중된다 → 시드 셔플로 다양성 확보. 셔플은 한 번만 하고 슬라이스.)

입력: --n 문항 수 / --data 코퍼스 출력 디렉토리 / --out 평가셋 YAML / --seed
출력: 없음(코퍼스 .md + 평가셋 YAML. 문항·문서 수를 stdout 에 출력)

사용: .venv/bin/python scripts/build_squad_bench.py --n 400
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import re

import yaml
from datasets import load_dataset

# answer_keywords 에서 뺄 기능어 — 포함 여부로 채점하므로 변별력이 없다.
_STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was"}


def doc_name(title: str, context: str) -> str:
    """(위키 제목, 문단 본문)을 코퍼스 파일명으로 바꾼다(제목 + 문단 md5 앞 6자리).

    제목당 문단이 여럿이므로 **문단 본문**을 해싱해야 문단이 유일하게 식별된다
    (HotpotQA 는 제목만 해싱 — 문단=제목이라).

    입력: title — 문서 제목 / context — 문단 본문
    출력: "Super_Bowl_50_a1b2c3.md" 형태 파일명
    """
    slug = re.sub(r"[^0-9A-Za-z]+", "_", title).strip("_")[:50]  # 파일명 길이 상한
    return f"{slug}_{hashlib.md5(context.encode()).hexdigest()[:6]}.md"


def keywords(answer: str) -> list[str]:
    """참조 정답에서 채점용 키워드(내용어)만 뽑는다(build_hotpot_bench 와 동일 규칙).

    입력: answer — 정답 문자열
    출력: 기능어를 제외한 토큰 리스트(비면 정답 원문 1개)
    """
    toks = [t for t in re.findall(r"[0-9A-Za-z]+", answer) if t.lower() not in _STOP]
    return toks or [answer]


def main() -> None:
    """SQuAD 검증셋을 시드 셔플해 앞 n문항으로 코퍼스와 평가셋을 만든다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--data", default="data/squad400")
    ap.add_argument("--out", default="config/eval_squad400.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("rajpurkar/squad", split="validation")
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)  # 한 번만 셔플 → 슬라이스는 nested(n=100 ⊂ n=400)
    picked = idx[: args.n]
    os.makedirs(args.data, exist_ok=True)

    written: set[str] = set()
    items = []
    for row in ds.select(picked):
        title, context = row["title"], row["context"]
        fname = doc_name(title, context)
        if fname not in written:
            body = context.strip()
            path = os.path.join(args.data, fname)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n{body}\n")
            written.add(fname)

        answer = row["answers"]["text"][0]  # SQuAD 는 정답 여러 표기 → 첫 표기를 참조로
        items.append(
            {
                "question": row["question"],
                "type": "single",  # SQuAD 는 설계상 전부 단일문단 단일홉
                "relevant_sources": [fname],
                "answer_keywords": keywords(answer),
                "reference_answer": answer,
            }
        )

    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(items, f, allow_unicode=True, sort_keys=False)

    print(f"문항 {len(items)} · 고유 문서 {len(written)} → {args.data}, {args.out}")


if __name__ == "__main__":
    main()
