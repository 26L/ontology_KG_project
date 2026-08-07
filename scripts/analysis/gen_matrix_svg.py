"""README 「핵심 결과 ①」의 3축 매트릭스 다이어그램 생성 (정적 SVG).

왜 스크립트인가: 수치가 바뀔 때마다 SVG 120줄을 손으로 고치는 건 유지보수가 안 된다.
**아래 ROWS 만 고치고 재실행**하면 좌표·폭·레이블이 전부 다시 계산된다.

제약: GitHub 은 <img> 로 SVG 를 렌더하므로 스크립트·외부폰트를 못 쓴다.
다크모드는 SVG 내부 @media (prefers-color-scheme) 로 처리한다(<img> 도 자체 문서 컨텍스트라 동작).
각주는 tspan 으로 이어 붙여 텍스트 폭을 손으로 추정하지 않는다.

입력: 없음(ROWS 상수) · 출력: docs/img/matrix_3axis.svg
사용: .venv/bin/python scripts/analysis/gen_matrix_svg.py   # 레포 루트에서
"""

# (기법, 계열, 단일사실, 다중홉, 관계)  — judge, n=400. None = 미실행
ROWS = [
    ("RAPTOR",       "계층",     0.915, 0.647, 0.432),
    ("hybrid",       "평면",     0.930, 0.623, 0.427),
    ("HippoRAG2",    "성숙그래프", 0.912, 0.623, None),
    ("standard",     "평면",     0.905, 0.613, 0.420),
    ("bm25",         "평면",     0.905, 0.532, 0.450),
    ("graphrag_e2b", "자체그래프", 0.812, 0.512, 0.367),
]
FAMILY_KEY = {"평면": "flat", "계층": "hier", "성숙그래프": "mgraph", "자체그래프": "ograph"}
PANELS = [
    ("단일사실", "SQuAD", 2),
    ("다중홉", "HotpotQA", 3),
    ("관계", "Re-DocRED", 4),
]

LABEL_W, BAR_W, GAP = 132, 214, 30
ROW_H, TOP = 34, 134   # TOP: 범례(baseline 90.5)와 패널 헤더가 겹치지 않게
LEFT = 26
W = LEFT + LABEL_W + 3 * BAR_W + 2 * GAP + 26
H = TOP + len(ROWS) * ROW_H + 96

CSS = """
  .bg{fill:#F4F5F8}.card{fill:#FFFFFF;stroke:#DDE0E8}
  .ttl{fill:#14161D}.sub{fill:#6B7080}.ax{fill:#767C8D}.val{fill:#14161D}
  .grid{stroke:#E4E6EE}.rule{stroke:#C9CDD8}.track{fill:#ECEEF4}
  .flat{fill:#2E3A8C}.hier{fill:#1F6B5C}.mgraph{fill:#6B4A9E}.ographb{fill:#A34532}
  .note{fill:#454A59}.grp{fill:#1F6B5C}.mv{fill:#A34532}
  @media (prefers-color-scheme: dark){
    .bg{fill:#101219}.card{fill:#171A23;stroke:#2B3040}
    .ttl{fill:#E7E9F0}.sub{fill:#7C8294}.ax{fill:#7C8294}.val{fill:#E7E9F0}
    .grid{stroke:#232836}.rule{stroke:#2B3040}.track{fill:#1E222D}
    .flat{fill:#98A6F2}.hier{fill:#5BC0A9}.mgraph{fill:#B08CE8}.ographb{fill:#E08D77}
    .note{fill:#B0B5C4}.grp{fill:#5BC0A9}.mv{fill:#E08D77}
  }
"""

FONT = ("system-ui,-apple-system,'Segoe UI','Apple SD Gothic Neo',"
        "'Malgun Gothic','Noto Sans KR',sans-serif")
MONO = "ui-monospace,'SF Mono','Cascadia Mono',Menlo,Consolas,monospace"

o = []
a = o.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
  f'height="{H}" font-family="{FONT}" role="img" '
  f'aria-label="6기법 × 3축 RAG 벤치마크 매트릭스">')
a(f"<style>{CSS}</style>")
a(f'<rect class="bg" width="{W}" height="{H}"/>')
a(f'<rect class="card" x="10" y="10" width="{W-20}" height="{H-20}" rx="6" stroke-width="1"/>')

a(f'<text class="ttl" x="{LEFT}" y="46" font-size="19" font-weight="700">'
  f'6기법 × 3축 매트릭스 — 질문 유형만 변수</text>')
a(f'<text class="sub" x="{LEFT}" y="68" font-size="12.5">'
  f'LLM-as-judge 정답률 · 각 축 n=400 · 임베딩(로컬 e5)·생성·judge 고정 · '
  f'judge는 사람 라벨과 Cohen&#8217;s κ=0.920</text>')

# 범례
lx = LEFT
for key, lab in (("flat", "평면"), ("hier", "계층 요약"),
                 ("mgraph", "성숙 그래프"), ("ographb", "자체 그래프")):
    a(f'<rect class="{key}" x="{lx}" y="82" width="9" height="9" rx="1.5"/>')
    a(f'<text class="sub" x="{lx+14}" y="90.5" font-size="11">{lab}</text>')
    lx += 20 + len(lab) * 11.5

# 패널 헤더
for pi, (name, src, _) in enumerate(PANELS):
    x0 = LEFT + LABEL_W + pi * (BAR_W + GAP)
    a(f'<text class="ttl" x="{x0}" y="{TOP-24}" font-size="13" font-weight="650">{name}</text>')
    a(f'<text class="sub" x="{x0}" y="{TOP-9}" font-size="10.5" font-family="{MONO}">{src}</text>')
    for t in (0.0, 0.5, 1.0):
        gx = x0 + t * BAR_W
        a(f'<line class="grid" x1="{gx:.1f}" y1="{TOP}" x2="{gx:.1f}" '
          f'y2="{TOP + len(ROWS)*ROW_H - 8}" stroke-width="1"/>')
    a(f'<text class="ax" x="{x0}" y="{TOP+len(ROWS)*ROW_H+10}" font-size="9.5" '
      f'font-family="{MONO}">0</text>')
    a(f'<text class="ax" x="{x0+BAR_W}" y="{TOP+len(ROWS)*ROW_H+10}" font-size="9.5" '
      f'font-family="{MONO}" text-anchor="end">1.0</text>')

# 행
for ri, (tech, fam, *vals) in enumerate(ROWS):
    y = TOP + ri * ROW_H
    cy = y + 11
    cls = FAMILY_KEY[fam]
    solid = "ographb" if cls == "ograph" else cls
    a(f'<rect class="{solid}" x="{LEFT}" y="{cy-7}" width="3" height="10" rx="1.5"/>')
    a(f'<text class="ttl" x="{LEFT+10}" y="{cy+3.5}" font-size="12.5" '
      f'font-weight="{"640" if ri < 3 else "440"}">{tech}</text>')
    for pi, v in enumerate(vals):
        x0 = LEFT + LABEL_W + pi * (BAR_W + GAP)
        a(f'<rect class="track" x="{x0}" y="{cy-6}" width="{BAR_W}" height="12" rx="2"/>')
        if v is None:
            a(f'<text class="ax" x="{x0+6}" y="{cy+3.5}" font-size="10.5" '
              f'font-family="{MONO}">미실행</text>')
            continue
        a(f'<rect class="{solid}" x="{x0}" y="{cy-6}" width="{v*BAR_W:.1f}" '
          f'height="12" rx="2"/>')
        a(f'<text class="val" x="{x0+v*BAR_W+7:.1f}" y="{cy+3.5}" font-size="11" '
          f'font-family="{MONO}" font-weight="600">{v:.3f}</text>')

# 각주 — 굵은 머리말과 본문을 tspan 으로 이어 붙인다(수동 x 좌표 추정 제거)
fy = TOP + len(ROWS) * ROW_H + 34
a(f'<line class="rule" x1="{LEFT}" y1="{fy-16}" x2="{W-LEFT}" y2="{fy-16}" stroke-width="1"/>')
NOTES = [
    ("grp", "최상위 3인방은 메커니즘이 서로 다르다",
     " — 평면 융합 · Personalized PageRank · 계층 요약이 전부 통계적 동급(McNemar 무유의)."),
    ("mv", "bm25만 질문 유형에 민감하다",
     " — 단일사실·관계는 상위권인데 다중홉에서만 유의하게 진다(p=0.001)."
     " 브리지 엔티티가 숨을 때만 벡터가 필요하다."),
    ("note", "자체 그래프는 두 축 모두 바닥",
     " — 같은 그래프 계열 HippoRAG2 와 0.11 차(p&lt;0.0001)."
     " 그래프 저성능은 방법론이 아니라 구현 성숙도다."),
]
for i, (cls, lead, rest) in enumerate(NOTES):
    a(f'<text x="{LEFT}" y="{fy + i*18}" font-size="11.5">'
      f'<tspan class="{cls}" font-weight="650">{lead}</tspan>'
      f'<tspan class="note">{rest}</tspan></text>')

a("</svg>")

open("docs/img/matrix_3axis.svg", "w", encoding="utf-8").write("\n".join(o))
print(f"docs/img/matrix_3axis.svg  ({W}×{H})")
