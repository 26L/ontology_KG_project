"""온톨로지 모델 — T-Box·클래스·표면형 정규화.

`methods/` 는 RAG 백엔드 어댑터 자리이고, 온톨로지는 **어댑터가 아니라 도메인 모델**이다.
채점기·KG 적재기·분석 스크립트가 전부 이걸 쓰므로 methods 에 두면 스크립트가 백엔드에
의존하게 된다. 그래서 별도 패키지로 뺀다.
"""
from .tbox import CLASSES, TBox, norm, normalize_class

__all__ = ["CLASSES", "TBox", "norm", "normalize_class"]
