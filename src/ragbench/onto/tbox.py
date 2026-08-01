"""T-Box(경량 온톨로지) + 표면형 정규화 — 채점기·추출기·KG 적재기가 공유하는 단일 정의.

왜 여기 모으나: 이 셋이 각자 `norm()`/`key()` 를 복제해 갖고 있었다(5곳). 정규화가 어긋나면
"모델이 틀린 것"과 "자를 다르게 댄 것"이 구분되지 않는다 — 실제로 유니코드 폴딩 누락으로
`Fernández`→`fern ndez` 가 되던 결함을 그렇게 놓쳤다. 정의는 하나여야 한다.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

# gold(DocRED) 와 동일한 클래스 체계 — 채점 정합성을 위해 임의로 늘리지 않는다.
CLASSES = ("PER", "ORG", "LOC", "TIME", "NUM", "MISC")

_CLASS_ALIAS = {
    "PERSON": "PER", "PEOPLE": "PER", "HUMAN": "PER",
    "ORGANIZATION": "ORG", "ORGANISATION": "ORG", "COMPANY": "ORG", "GROUP": "ORG",
    "LOCATION": "LOC", "PLACE": "LOC", "GPE": "LOC", "COUNTRY": "LOC", "CITY": "LOC",
    "DATE": "TIME", "YEAR": "TIME", "TIMES": "TIME",
    "NUMBER": "NUM", "QUANTITY": "NUM", "CARDINAL": "NUM",
    "WORK": "MISC", "EVENT": "MISC", "CONCEPT": "MISC", "PRODUCT": "MISC",
    "LANGUAGE": "MISC", "NATIONALITY": "MISC", "OTHER": "MISC",
}


def norm(s: str) -> str:
    """표면형 정규화 — 유니코드 폴딩 후 소문자·구두점 제거·공백 축약.

    폴딩이 필요한 이유(2026-08-01 실측): ASCII 만 남기면 `Fernández` 가 `fern ndez` 로 쪼개져
    gold 의 ASCII 표기 `Fernandez` 와 못 맞는다. **모델 결함이 아니라 채점기 결함**이었고
    gold 표면형 154개·우리 노드 152개가 영향받았다. NFKD 분해 후 결합문자를 떼어 접는다.

    입력: s — 원본 표면형
    출력: 정규화 문자열(`U.S.` → `u s`)
    """
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", s.lower())).strip()


def normalize_class(typ: str) -> str:
    """LLM 이 붙인 타입 → DocRED 6클래스. 모르는 값은 MISC 로 접는다.

    입력: typ — 추출된 타입 문자열
    출력: CLASSES 중 하나
    """
    t = re.sub(r"[^A-Za-z]", "", (typ or "")).upper()
    if t in CLASSES:
        return t
    return _CLASS_ALIAS.get(t, "MISC")


class TBox:
    """경량 온톨로지 — 클래스·관계·도메인/레인지 허용쌍(scripts/build_docred_tbox.py 산출).

    쓰임 셋: ① 추출 프롬프트의 후보 관계 가지치기 ② 후처리 적합성 검증(위반 트리플 폐기)
    ③ 온톨로지 인지 검색의 하위 속성 순회.

    ⚠️ 적합성 위반율을 **T-Box 로 걸러 만든 그래프**에 적용하면 순환논증이다(같은 자로 걸러
    같은 자로 잼). 의미 있는 위반율은 T-Box 로 만들지 않은 그래프에서만 나온다.
    """

    def __init__(self, path: str, subsum_path: str | None = None) -> None:
        """T-Box JSON 을 읽어 조회 인덱스를 만든다.

        입력: path — docred_tbox.json / subsum_path — subsumption 닫힘 JSON(선택)
        출력: 없음(self.allowed/label/name2pid/subsum 구성)
        """
        data = json.load(open(path, encoding="utf-8"))
        self.allowed: dict[str, list[str]] = data["allowed_by_pair"]
        self.label: dict[str, str] = {r: v["label"] for r, v in data["relations"].items()}
        # LLM 이 P-ID 대신 라벨명을 뱉는 경우를 되돌리기 위한 역인덱스
        self.name2pid = {v.lower(): r for r, v in self.label.items()}
        # 형식 온톨로지(Wikidata rdfs:subPropertyOf 폐포) — 적합성 검증에 추론을 쓴다
        self.subsum: dict[str, set[str]] = {}
        if subsum_path and os.path.exists(subsum_path):
            self.subsum = {k: set(v) for k, v in
                           json.load(open(subsum_path, encoding="utf-8")).items()}

    def candidates(self, types: set[str]) -> list[str]:
        """문서에 실재하는 타입들이 만들 수 있는 관계 후보(빈도순 합집합).

        입력: types — 이 문서에서 관측된 클래스 집합
        출력: P-ID 리스트. 타입쌍이 허용하지 않는 관계는 애초에 제시하지 않는다.
        """
        out: list[str] = []
        for a in types:
            for b in types:
                for r in self.allowed.get(f"{a}|{b}", []):
                    if r not in out:
                        out.append(r)
        return out

    def conforms(self, ht: str, pid: str, tt: str) -> bool:
        """트리플이 도메인/레인지를 지키는지 — 적합성 검증(온톨로지 선행 2).

        subsumption 닫힘이 있으면 **추론을 적용**한다: 예측 관계가 그 타입쌍에 직접 허용돼
        있지 않아도 **상위 속성이 허용돼 있으면 적합**으로 본다(P131 ⊑ P276 이고 P276 이
        LOC|LOC 에 허용되면 P131 도 허용). 제약 판정에 추론을 쓰는 것이지 채점 완화가 아니다.
        """
        ok = self.allowed.get(f"{ht}|{tt}", ())
        if pid in ok:
            return True
        return bool(self.subsum.get(pid, set()) & set(ok))

    def to_pid(self, label: str) -> str | None:
        """추출된 관계 표기를 P-ID 로 정규화한다(P-ID 그대로거나 라벨명이거나).

        입력: label — 추출된 관계 문자열
        출력: P-ID. 어느 쪽으로도 해석 안 되면 None(폐기 대상)
        """
        s = (label or "").strip()
        m = re.search(r"\bP\d+\b", s, re.I)
        if m and m.group(0).upper() in self.label:
            return m.group(0).upper()
        return self.name2pid.get(s.lower())
