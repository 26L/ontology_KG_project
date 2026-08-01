"""추출 인프라 — 체크포인트 캐시·청크 키·진행 로그·표면형 정리.

왜 여기로 뺐나: `graphrag_e2b` 안에 있던 이 코드를 `graphrag_onto` 가 **비공개 이름째로**
가져다 썼고(`_ExtractCache`·`_log`·`_cache_key`…), 분석 스크립트까지 거기 붙었다.
메서드 어댑터끼리 사적으로 얽히고 스크립트가 백엔드에 의존하는 구조였다.
추출 인프라는 특정 기법의 것이 아니므로 공용 모듈로 분리하고 **공개 이름**을 준다.

(도메인별 정규화 `normalize_type`/`normalize_rel` 은 사내 도메인 전용이라 graphrag_e2b 에 남긴다.)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time


EXTRACT_TIMEOUT_S = 120.0   # 청크당 LLM 호출 상한. 넘으면 그 청크만 포기하고 진행.
EXTRACT_RETRIES = 3         # 타임아웃·일시장애(502/503) 재시도 횟수
PROGRESS_EVERY = 50         # 진행 로그 간격(청크). stderr 로 즉시 flush.


def log(msg: str) -> None:
    """진행/경고를 stderr 로 **즉시 flush** 해서 출력한다.

    tqdm 진행바는 버퍼에 갇혀 파이프 뒤에서 안 보인다 — 행(hang) 감지가 늦어진
    직접 원인이었다. 이 로그는 라인 단위로 바로 나간다.

    입력: msg — 출력할 한 줄
    출력: 없음(stderr 출력)
    """
    # 앞의 \n: tqdm 진행바가 \r 로 같은 줄을 물고 있어, 붙이면 로그가 섞여 안 보인다.
    print(f"\n[extract] {msg}", file=sys.stderr, flush=True)


def cache_key(text: str) -> str:
    """청크 본문으로 체크포인트 키를 만든다(본문이 같으면 추출 결과도 같다).

    입력: text — 추출에 넣는 청크 본문
    출력: sha1 16자리 키
    """
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class ExtractCache:
    """추출 체크포인트 — 청크별 결과를 JSONL 로 append 해 중단 시 재개를 가능하게 한다.

    왜: 2026-07-22 인덱싱이 2h42m 만에 행(hang)했는데 중간 결과가 **0** 이었다.
    LLM 호출 1건이 끝날 때마다 즉시 디스크에 붙이므로, 언제 죽어도 그때까지가 남는다.
    스레드/코루틴이 섞이므로 파일 쓰기는 락으로 직렬화한다.
    """

    def __init__(self) -> None:
        """빈 캐시 상태로 초기화한다(open 전까지 아무 것도 하지 않음)."""
        self._data: dict[str, tuple[list, list]] = {}
        self._fh = None
        self._lock = threading.Lock()
        self._done = 0
        self._total = 0
        self._t0 = 0.0

    def open(self, path: str | None, total: int) -> None:
        """기존 체크포인트를 읽어들이고 append 핸들을 연다.

        입력: path — JSONL 경로(None 이면 캐시 비활성) / total — 전체 청크 수
        출력: 없음(재개 가능 건수를 로그로 알림)
        """
        self._data, self._done, self._total, self._t0 = {}, 0, total, time.time()
        if not path:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # 죽는 순간 잘린 마지막 줄은 버린다
                    self._data[rec["k"]] = (rec["e"], rec["r"])
        self._fh = open(path, "a", encoding="utf-8")
        if self._data:
            log(f"체크포인트 {len(self._data)}건 재사용 → 남은 {max(total - len(self._data), 0)}건만 호출")

    def get(self, key: str) -> tuple[list, list] | None:
        """캐시된 추출 결과를 돌려준다(없으면 None)."""
        return self._data.get(key)

    def put(self, key: str, ents: list, rels: list) -> None:
        """추출 결과를 메모리와 디스크(JSONL)에 즉시 기록한다."""
        self._data[key] = (ents, rels)
        if self._fh is None:
            return
        with self._lock:
            self._fh.write(json.dumps({"k": key, "e": ents, "r": rels}, ensure_ascii=False) + "\n")
            self._fh.flush()

    def tick(self) -> None:
        """청크 1건 완료를 세고, PROGRESS_EVERY 마다 진행률·ETA 를 찍는다."""
        with self._lock:
            self._done += 1
            done, total = self._done, self._total
        if done % PROGRESS_EVERY == 0 and total:
            elapsed = time.time() - self._t0
            eta = elapsed / done * (total - done) if done else 0
            log(f"{done}/{total} ({done / total:.0%}) · 경과 {elapsed / 60:.0f}분 · 남은 ~{eta / 60:.0f}분")

    def close(self) -> None:
        """append 핸들을 닫는다(다음 open 까지 캐시는 메모리에만 남음)."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def normalize_name(name: str) -> str:
    """엔티티 이름 정규화(L2 병합용): 인용괄호·따옴표 제거 → 「복지 규정」=복지 규정.
    같은 이름이 되면 LlamaIndex가 id(=name) 기준으로 자동 병합한다.

    입력: name — 추출된 원본 엔티티 이름
    출력: 앞뒤 괄호·따옴표를 벗기고 공백을 정리한 이름
    """
    name = (name or "").strip()
    name = re.sub(r"^[「『“\"'\[\(《]+|[」』”\"'\]\)》]+$", "", name).strip()
    return name
