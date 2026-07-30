# ragbench 재현 이미지 — 검색 3계열(평면·자체그래프·계층) + 로컬 e5(GPU). 온톨로지 환경의 base.
#
# 왜: 이 프로젝트는 의존성 지옥을 여러 번 겪었다(numba↔numpy, torch 다운그레이드).
# 이 이미지는 그 **정확한 작동 상태를 재현**한다(numba<0.60 핀 등) → clone+build 로 벤치 재현.
#
# ⚠️ HippoRAG2(성숙그래프)는 torch 2.5.1+vllm 특수 의존성이라 base 에서 제외(아래 주석 참고).
#    base 는 flat(standard/bm25/hybrid)·graphrag_e2b·RAPTOR 3계열을 재현한다.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf_cache
WORKDIR /app

# 빌드도구(휠 없는 패키지 대비) + git(일부 pip 의존성)
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

# 의존성 레이어(캐시) — pyproject + requirements 먼저
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN uv pip install --system -e . \
 && uv pip install --system -r requirements.txt \
 && uv pip install --system \
      "torch==2.5.1" \
      llama-index-embeddings-huggingface \
      sentence-transformers \
      fastapi "uvicorn[standard]"

# HippoRAG2(선택·무거움) — 필요 시 주석 해제(빌드 시간·이미지 크기 크게 증가):
# RUN uv pip install --system hipporag

# 코드 나머지
COPY scripts ./scripts
COPY config ./config

# 기본은 대화형(compose 가 override). 실행 예:
#   docker compose run --rm ragbench ragbench eval --config config/squad400.yaml --method raptor --eval-set config/eval_squad400.yaml --judge
CMD ["bash"]
