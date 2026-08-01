# 일회성 분석 스크립트

파이프라인 도구가 아니라 **특정 판단을 위해 한 번 재고 결론을 남긴** 스크립트들이다.
재실행은 가능하지만 정기 실행 대상이 아니며, 결론은 [docs/DESIGN.md](../../docs/DESIGN.md)에 있다.

| 스크립트 | 무엇을 판단했나 | 결론 |
| --- | --- | --- |
| `diagnose_edge_gap.py` | 미연결 gold 관계를 D1(엔티티)/D2(표면형)/D3(관계)로 분해 | 청크 분리는 원인 아님 · 격차의 67.7%가 망라성 문제 → 처방을 2패스로 바꿈 |
| `resolve_entities.py` | 엔티티 해소(canonical id)가 값어치 있나 | 축약률 1.0%·보수적 병합은 −0.007 순손실 → **구현하지 않음** |

> 파이프라인 도구(`build_docred_tbox.py`·`build_docred_owl.py`·`build_kg_neo4j.py`·
> `eval_extraction.py`)는 `scripts/` 최상위에 있다.
