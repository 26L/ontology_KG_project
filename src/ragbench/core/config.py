"""실험 설정 로딩. 기법/임베딩/청킹 파라미터는 모두 여기로 — 하드코딩 금지 (CLAUDE.md §7)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class LLMConfig:
    """생성 LLM 설정 — provider(공급자)·model(모델 ID)·temperature(무작위성)·max_tokens(출력 상한).

    num_ctx 는 Ollama 입력 컨텍스트 창, thinking 은 Gemini thinking 사용 여부.
    """
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.1
    max_tokens: int = 1024
    num_ctx: int = 4096  # 입력 컨텍스트 창(Ollama). 기본 4096 — 온디바이스 제약
    thinking: bool = True  # Gemini thinking. 추출·요약·채점엔 불필요 → False로 비용/속도 절감


@dataclass
class EmbedConfig:
    """임베딩 설정 — provider(공급자: openai/gemini/local 등)·model(임베딩 모델 ID)."""
    provider: str = "openai"
    model: str = "text-embedding-3-small"


@dataclass
class OntoConfig:
    """온톨로지 트랙 전용 설정 — 최상위에 흩어져 있던 5개 필드를 한 섹션으로 묶는다.

    tbox: T-Box JSON(클래스·관계·도메인/레인지) / subsum: subsumption 닫힘(형식 온톨로지 추론)
    rel_info: P-ID→라벨(질문 파싱·라벨 대조) / repair: 위반 트리플을 역방향이 적합하면 뒤집기
    exhaustive: 엔티티 '망라 추출' 지시 사용 여부(요인 분리 애블레이션 — 실측상 이득 미미)
    """
    tbox: str | None = None
    subsum: str | None = None
    rel_info: str | None = None
    repair: bool = False
    exhaustive: bool = True


@dataclass
class MeshConfig:
    """BioASQ 온톨로지 축 전용 — MeSH(사람 큐레이션 시소러스) 기반 검색 설정.

    sidecar: {문서파일명: [{ui,name,major}…]} — PubMed 이 문서에 붙여둔 MeSH 표제어.
             **코퍼스 본문에는 넣지 않는다**(넣으면 온톨로지 정보가 검색에 새어 실험 오염).
    tree:    {UI: {name, tree:[번호…]}} — 트리번호는 prefix 가 곧 상위 개념이라
             subsumption 이 문자열 비교로 끝난다(추론기 불필요).
    subsumption: 계층 하향 확장 사용 여부. **이 팔의 유일한 변수**(대조군은 False).
    df_max:  이 비율을 넘는 흔한 표제어는 질의 매칭에서 제외(Humans 는 문서 78%에 붙어 변별력 0).
    """
    sidecar: str | None = None
    tree: str | None = None
    subsumption: bool = True
    df_max: float = 0.10


@dataclass
class Config:
    """실험 전체 설정 — LLM·임베딩 + 청킹(chunk_size/overlap)·검색(top_k)·경로(data_dir/storage_dir).

    extract_lang 은 그래프 추출 프롬프트 언어, answer_style 은 답변 형식(공개벤치=short),
    hipporag_* 는 HippoRAG 어댑터 전용 override.
    """
    llm: LLMConfig = field(default_factory=LLMConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 4
    data_dir: str = "data"
    storage_dir: str = "storage"
    extract_lang: str = "ko"  # 그래프 추출 프롬프트 언어("ko" 사내도메인 / "en" 범용). 외부벤치용.
    answer_style: str = "default"  # 생성 답변 형식. "short"=공개벤치용 짧은답(EM/F1 비교 가능)
    hipporag_embedding: str | None = None  # HippoRAG 임베딩(기본 facebook/contriever). e5는 OpenAI호환 서버.
    hipporag_embedding_base_url: str | None = None  # e5 OpenAI호환 서버 URL(공정비교). 이름에 "text-embedding" 필요.
    hipporag_llm_base_url: str | None = None  # HippoRAG 내부 LLM(OpenIE+트리플필터) 엔드포인트. 기본 Gemini. NIM 등 override.
    hipporag_llm_model: str | None = None     # 내부 LLM 모델. 기본 cfg.llm.model. NIM: meta/llama-3.3-70b-instruct
    hipporag_llm_key_env: str | None = None   # 내부 LLM API키 환경변수명. 기본 GEMINI_API_KEY. NIM: NVIDIA_API_KEY
    hipporag_openie_workers: int = 0           # OpenIE 동시성 상한(0=미적용). RPM 초과 청크 누락 방지용
    extract_workers: int = 1         # 그래프 추출 동시성. 2패스 계열은 문서당 2회 호출이라 상향 여지
    max_triplets_per_chunk: int = 8  # graphrag/schema 계열 청크당 트리플 상한(gold 밀도에 맞춰 조정)
    onto: OntoConfig = field(default_factory=OntoConfig)  # 온톨로지 트랙 전용(§DESIGN 온톨로지)
    mesh: MeshConfig = field(default_factory=MeshConfig)  # BioASQ 온톨로지 축(MeSH 계층 검색)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        """YAML 파일에서 설정을 읽어 Config 를 만든다(없으면 기본값).

        입력: path — 설정 YAML 경로. None 이면 전부 기본값
        출력: llm/embed 는 중첩 dataclass 로, 나머지 키는 최상위 필드로 채운 Config
        """
        data: dict = {}
        if path:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        llm = LLMConfig(**(data.get("llm") or {}))
        embed = EmbedConfig(**(data.get("embed") or {}))
        onto = OntoConfig(**(data.get("onto") or {}))
        mesh = MeshConfig(**(data.get("mesh") or {}))
        top = {k: v for k, v in data.items() if k not in ("llm", "embed", "onto", "mesh")}
        return cls(llm=llm, embed=embed, onto=onto, mesh=mesh, **top)
