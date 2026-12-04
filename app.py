"""
똥피하기 - 웹 버전 (Streamlit)

    streamlit run app.py

게임: 혼자 하기 / 학습된 AI와 대결
AI 성장 레이스: 1세대 ~ 마지막 세대 AI가 같은 똥을 동시에 피한다
학습 그래프: 세대별 실력, 센서 실험 비교, 이론적 한계와 비교
"""
import glob
import os
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from brain import Brain
from web_view import UI, live_html, race_html, stylesheet

RUN_DIR = "results/run"
RANDOM_BASELINE = 253     # 무작위로 움직일 때 평균 생존 프레임 (plot.py와 같은 값)
BEST_IMITATION = "imitate64"   # 게임 상대·레이스에 쓰는 모방 학습 AI (시험 20판에서 가장 잘한 것)
BEST_COMBO = "ga_from_imitate"  # 모방 학습으로 시작해 유전 알고리즘으로 다듬은 AI (시험 60판에서 가장 잘한 것)

st.set_page_config(page_title="똥피하기 AI", page_icon="ui/favicon.png", layout="wide")

# ---------------- 디자인: ui/tokens.css (Console 테마) ----------------
# 글꼴: 라틴 글자 Host Grotesk, 한글 Pretendard, 잰 값(초·세대) Atkinson Hyperlegible Mono
FONT_IMPORTS = (
    '@import url("https://fonts.googleapis.com/css2?family=Host+Grotesk:wght@400;500'
    '&family=Atkinson+Hyperlegible+Mono:wght@400;500&display=swap");\n'
    '@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");\n')
st.html(f"<style>{FONT_IMPORTS}{stylesheet()}</style>")

TOKENS = dict(re.findall(r"--([\w-]+):\s*([^;]+);", (UI / "tokens.css").read_text(encoding="utf-8")))


def tok(name):
    """토큰 값 (var(--x)는 따라가서 푼다). 그래프 색·글꼴을 화면과 맞추는 데 쓴다"""
    value = TOKENS[name].strip()
    ref = re.fullmatch(r"var\(--([\w-]+)\)", value)
    return tok(ref.group(1)) if ref else value


FONT = tok("font-body")


def styled(chart, height=320):
    """Altair 그래프를 Console 테마로: 투명 바탕, 1px 격자, 흐린 축 글씨"""
    return (chart.properties(height=height, background="transparent")
            .configure(font=FONT)
            .configure_view(stroke=None)
            .configure_axis(domainColor=tok("color-rule-2"), gridColor=tok("color-rule"), tickColor=tok("color-rule-2"),
                            labelColor=tok("color-muted"), titleColor=tok("color-muted"), labelFont=FONT, titleFont=FONT,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500, labelPadding=6, titlePadding=10)
            .configure_axisX(grid=False)
            .configure_legend(labelColor=tok("color-ink-2"), labelFont=FONT, labelFontSize=13, symbolStrokeWidth=2.5,
                              padding=0, rowPadding=8, columnPadding=24))


def show(chart, height=320):
    st.altair_chart(styled(chart, height), use_container_width=True, theme=None)


def reading_html(items, cols=None):
    """[(이름, 값, 단위)] → 잰 값을 크게 보여 주는 줄 (Console 테마의 '읽은 값').
    한 줄에 cols개 (기본: 4개까지는 한 줄, 넘으면 두 줄로 나눔)"""
    cells = "".join(f'<div><dt>{label}</dt><dd><span class="reading">{value}</span>{unit}</dd></div>'
                    for label, value, unit in items)
    cols = cols or (len(items) if len(items) <= 4 else -(-len(items) // 2))
    return f'<dl class="readings" style="--cols: {cols}">{cells}</dl>'


def section_head(title, unit=None, first=False):
    st.html(f'<h2 class="section-head{" section-head--first" if first else ""}">{title}</h2>' + (f'<p class="section-unit">{unit}</p>' if unit else ""))


@st.cache_resource
def load_brain(path):
    return Brain.load(path)


def snapshots():
    """results/run/gen_XXXX.npz → [(세대 번호, 경로)] 세대 순"""
    found = []
    for path in glob.glob(os.path.join(RUN_DIR, "gen_*.npz")):
        m = re.search(r"gen_(\d+)\.npz$", path)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def lines(df, colors=None, x_title="세대", y_title="초", dashed=()):
    """확대/이동이 안 되는 고정 선 그래프 (발표 중 스크롤하다 그래프가 움직이지 않게)
    colors: 토큰 이름 목록 (열 순서대로), dashed: 점선으로 그릴 기준선 이름들"""
    data = df.reset_index(names="x").melt("x", var_name="항목", value_name="y")
    color = alt.Color("항목:N", sort=list(df.columns), legend=alt.Legend(orient="bottom", title=None, labelLimit=0, columns=2),
                      scale=alt.Scale(domain=list(df.columns), range=[tok(c) for c in colors]) if colors else alt.Undefined)
    dash = alt.StrokeDash("항목:N", sort=list(df.columns), legend=None,
                          scale=alt.Scale(domain=list(df.columns), range=[[5, 4] if c in dashed else [1, 0] for c in df.columns]))
    chart = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("x:Q", title=x_title, axis=alt.Axis(tickMinStep=1, format="d")),   # 세대·라운드는 정수
        y=alt.Y("y:Q", title=y_title, axis=alt.Axis(tickCount=5)), color=color, strokeDash=dash,
        tooltip=[alt.Tooltip("항목:N"), alt.Tooltip("x:Q", title=x_title), alt.Tooltip("y:Q", title=y_title, format=".1f")])
    show(chart)


def read_log(folder):
    df = pd.read_csv(os.path.join(folder, "log.csv")).set_index("generation")
    return df / 60                                  # 프레임 → 초


def ai_label(name):
    """results/ 폴더 이름 → 화면에 보일 이름"""
    if name == "run":
        return "유전 알고리즘 AI"
    path = os.path.join("results", name, "best_brain.npz")
    if name.startswith("ga_from_imitate") and os.path.exists(path):
        return f"모방 학습 → 유전 알고리즘 (뉴런 {load_brain(path).w['w1'].shape[1]}개)"
    if name.startswith("imitate") and os.path.exists(path):
        b = load_brain(path)
        how = "선생님 행동만 정답" if "teacher" in name else "안전한 행동 다 정답"
        return f"모방 학습 AI ({how}, 센서 {len(b.eye.offsets)}개, 뉴런 {b.w['w1'].shape[1]}개)"
    return name


def brain_size(name):
    b = load_brain(os.path.join("results", name, "best_brain.npz"))
    return len(b.eye.offsets), b.w["w1"].shape[1]


def imitation_runs():
    """results/imitate*/ 중 학습이 끝난 것들 (선생님 행동만 정답 → 안전한 행동 다 정답, 그 안에서 크기 순)"""
    names = [os.path.basename(os.path.dirname(p)) for p in glob.glob("results/imitate*/best_brain.npz")]
    return sorted(names, key=lambda n: ("teacher" not in n, brain_size(n)))


SHORT_LABEL = {"run": "유전 알고리즘", BEST_IMITATION: "모방 학습", BEST_COMBO: "모방 → 유전 알고리즘"}


def opponents():
    """게임 상대로 고를 수 있는 AI: 유전 알고리즘 / 모방 학습 / 모방 학습 → 유전 알고리즘"""
    return ["run"] + [n for n in (BEST_IMITATION, BEST_COMBO) if os.path.exists(f"results/{n}/best_brain.npz")]


def item(kind, name):
    """아이템 이름 + 게임 속 그림과 같은 모양의 작은 아이콘 (ui/app.css의 .item--*)"""
    return f'<span class="item item--{kind}">{name}</span>'


st.html(f"""<header class="masthead">
  <div class="masthead__title">
    <h1>똥피하기 AI</h1>
    <p class="lead">규칙을 하나도 모르는 AI가 유전 알고리즘으로 스스로 배워서 깨는 프로젝트입니다.</p>
  </div>
  <dl class="legend">
    <div><dt><span class="swatch swatch--person"></span>호박색</dt><dd>나 (사람)</dd></div>
    <div><dt><span class="swatch swatch--ai"></span>파란색</dt><dd>학습된 AI</dd></div>
  </dl>
</header>""")
tab_game, tab_race, tab_graph = st.tabs([":material/sports_esports: 게임", ":material/genetics: AI 성장 레이스",
                                         ":material/monitoring: 학습 그래프"])

# ---------------- 게임 ----------------
with tab_game:
    game, guide = st.columns([1, 1], gap="large")
    with game:
        rival = st.segmented_control("대결 상대", opponents(), default="run", required=True,
                                     format_func=lambda n: SHORT_LABEL.get(n, ai_label(n))) or "run"
        st.caption(ai_label(rival))
        st.iframe(live_html(load_brain(os.path.join("results", rival, "best_brain.npz"))), height=850)
    with guide:
        st.html(f"""<section class="guide">
  <h2>하는 법</h2>
  <ol class="steps">
    <li>위에서 <b>AI와 대결</b> 또는 <b>혼자 하기</b>를 고릅니다.</li>
    <li>게임 화면을 <b>한 번 클릭</b>하면 시작합니다.</li>
    <li>키보드 <kbd>←</kbd> <kbd>→</kbd>, 아래 <b>화살표 버튼</b>, 또는 화면을 <b>누른 채 끌어서</b> 움직입니다 (모바일 OK).</li>
    <li><kbd>R</kbd> 또는 클릭으로 다시 시작합니다. 소리 버튼으로 소리를 끌 수 있습니다.</li>
    <li><b>10초마다 스테이지</b>가 올라가며 똥이 <b>커지고, 빨라지고, 더 자주</b> 떨어집니다.</li>
  </ol>
  <dl class="modes">
    <div><dt>AI와 대결</dt>
      <dd>파란 캐릭터가 학습된 AI, 호박색 캐릭터가 나입니다. 같은 똥을 피해서 더 오래 버틴 쪽이 이깁니다.
      AI 머리 위 칸들은 AI의 눈(센서)으로, 똥이 곧 떨어질 칸이 빨갛게 차오릅니다.</dd></div>
    <div><dt>혼자 하기</dt>
      <dd>8초마다 아이템이 떨어집니다. {item("shield", "방패")} 3초 무적, {item("slow", "모래시계")} 3초 동안 똥이 느려짐.
      최고 기록이 브라우저에 저장됩니다.</dd></div>
    <div><dt>AI 대결 + 아이템</dt>
      <dd>게임 위의 <b>아이템</b> 버튼으로 켜고 끕니다 (기본은 꺼짐 = 파이썬과 같은 규칙).
      대결에서는 {item("shield", "방패")} 3초 무적, {item("speed", "번개")} 3초 동안 1.5배 빠르게이고, 효과는 <b>먹은 사람만</b> 받습니다.</dd></div>
  </dl>
  <figure class="formula">
    <p class="measured">선호계수 = 1 − 가로 거리 ÷ 160px</p>
    <figcaption>AI는 아이템마다 선호계수를 매깁니다: 바로 위면 1, 160px 넘게 떨어졌거나 제때 닿을 수 없으면 0.
    선호계수가 그쪽 칸의 위험도보다 크면 따라가고, 아니면 원래대로 피합니다.
    파란 점선과 '선호 0.72' 같은 숫자가 AI가 노리는 아이템입니다.</figcaption>
  </figure>
</section>""")

# ---------------- AI 성장 레이스 ----------------
with tab_race:
    snaps = snapshots()
    if not snaps:
        st.info("세대별 AI가 없습니다. `python train.py`로 학습하면 results/run/gen_XXXX.npz가 생깁니다.")
    else:
        left, right = st.columns([1, 1], gap="large")
        with right:
            st.html("""<section class="guide">
  <h2>세대마다 얼마나 똑똑해졌을까?</h2>
  <p>유전 알고리즘 학습 중간중간의 '그 세대 최고 AI'를 저장해 두었다가, <b>똑같은 똥</b>을 동시에 피하게 했습니다.
  오래 버틴 순으로 오른쪽 위에 순위가 나옵니다.</p>
  <p>후반 세대는 오래 버티니 위의 <b>x4, x8 배속</b> 버튼을 쓰세요. 똥은 매번 무작위라 판마다 결과가 조금씩 다릅니다.
  오래된 세대일수록 어두운 파란색, 최근 세대일수록 밝은 파란색입니다.</p>
</section>""")
            gens = [g for g, _ in snaps]
            picked = st.pills("레이스에 내보낼 세대", gens, selection_mode="multi", default=gens,
                              format_func=lambda g: f"{g}세대") or []
            with_imitate = BEST_IMITATION in opponents() and st.toggle(
                "모방 학습 AI도 같이 달리기", help="같은 크기의 뇌로, 유전 알고리즘 대신 계획자를 따라 배운 AI")
            with_combo = BEST_COMBO in opponents() and st.toggle(
                "모방 학습 → 유전 알고리즘 AI도 같이 달리기",
                help="모방 학습 AI를 출발점으로 유전 알고리즘 150세대를 더 돌린 AI")
            st.caption("AI의 눈과 뇌: " + load_brain(snaps[-1][1]).describe())
        with left:
            entries = [(f"{g}세대", load_brain(p)) for g, p in snaps if g in picked]
            refs = []
            if with_imitate:
                refs.append(("모방 학습", load_brain(f"results/{BEST_IMITATION}/best_brain.npz")))
            if with_combo:
                refs.append(("모방→유전", load_brain(f"results/{BEST_COMBO}/best_brain.npz")))
            if entries or refs:
                st.iframe(race_html(entries, refs), height=790)
            else:
                st.warning("세대를 하나 이상 골라 주세요.")

# ---------------- 학습 그래프 ----------------
with tab_graph:
    if os.path.exists(os.path.join(RUN_DIR, "log.csv")):
        section_head("세대별 실력", "생존 시간, 초", first=True)
        df = read_log(RUN_DIR).rename(columns={"best": "그 세대 1등", "average": "평균",
                                               "median": "중앙값", "validation": "처음 보는 판 시험"})
        df["무작위로 움직이기"] = RANDOM_BASELINE / 60
        chart_col, note_col = st.columns([3, 1], gap="large")
        with chart_col:
            lines(df[["처음 보는 판 시험", "그 세대 1등", "평균", "무작위로 움직이기"]],
                  ["color-cool", "color-muted", "color-rule-2", "color-muted"], dashed=("무작위로 움직이기",))
        with note_col:
            top = df["처음 보는 판 시험"].idxmax()
            st.html(reading_html([("처음 보는 판 시험, 최고", f"{df['처음 보는 판 시험'].max():.1f}", f"초, {top}세대"),
                                  ("무작위로 움직이기", f"{RANDOM_BASELINE / 60:.1f}", "초")], cols=1))
            st.caption("'처음 보는 판 시험' = 그 세대 상위 AI를 학습 때 안 본 똥 패턴으로 다시 시험한 점수. "
                       "운 좋게 쉬운 판을 만난 AI를 걸러낸다.")

    exp_path = "results/experiments.csv"
    if os.path.exists(exp_path):
        section_head("실험: AI의 눈과 뇌를 바꾸면 더 잘할까?", "처음 보는 판 평균 생존 시간, 초")
        ex = pd.read_csv(exp_path)
        best_exp = ex.loc[ex["mean_sec"].idxmax(), "description"]
        chart_col, note_col = st.columns([3, 2], gap="large")
        with chart_col:
            bars = alt.Chart(ex).mark_bar(size=22, cornerRadiusEnd=2).encode(
                x=alt.X("mean_sec:Q", title=None, axis=alt.Axis(tickCount=4)),
                y=alt.Y("description:N", sort=None, title=None, axis=alt.Axis(labelLimit=0, ticks=False, domain=False)),
                color=alt.condition(alt.datum.description == best_exp, alt.value(tok("color-cool")), alt.value(tok("color-rule-2"))),
                tooltip=[alt.Tooltip("description:N", title="설정"), alt.Tooltip("mean_sec:Q", title="평균(초)"),
                         alt.Tooltip("median_sec:Q", title="중앙값(초)")])
            text = bars.mark_text(align="left", dx=6, font=tok("font-outlier"), fontSize=13,
                                  color=tok("color-ink-2")).encode(text=alt.Text("mean_sec:Q", format=".1f"), color=alt.value(tok("color-ink-2")))
            show(bars + text, height=34 * len(ex))
        with note_col:
            st.markdown(
                "모두 같은 조건(같은 seed, 100세대, 150마리)으로 학습하고 처음 보는 같은 30판으로 시험했다 "
                "(`python watch.py --compare ...`).\n\n"
                "- **센서를 넓히면 오히려 나빠졌다.** 입력이 늘면 유전 알고리즘이 맞춰야 할 가중치가 많아져 학습이 느려진다.\n"
                "- **AI가 죽는 장면을 분석하니 '좌우로 떨기'였다.** 똥 경계가 센서 위에 걸리면 7px 움직일 때마다 "
                "센서 값이 0↔1로 깜빡이고, AI는 왼쪽·오른쪽을 번갈아 누르며 제자리에서 떨다 맞았다. "
                "죽기 0.5초 전에는 30판 모두 피할 길이 있었다.\n"
                "- 그래서 **부드러운 센서**(경계에서 위험도가 서서히 변함)와 **직전 행동 기억**을 넣었다. "
                "둘 다 넣은 것이 가장 좋았지만 차이는 작았다 → 마지막 학습(300세대)은 이 설정으로 했다.")

    imitations = imitation_runs()
    if imitations:
        section_head("모방 학습: 계획자를 따라 배우면?", "처음 보는 판 평균, 초")
        rounds = pd.DataFrame({ai_label(n): pd.read_csv(f"results/{n}/log.csv").set_index("round")["validation"] / 60
                               for n in imitations})
        ramp = ["color-race-2", "color-race-3", "color-race-4", "color-race-5", "color-race-6", "color-race-1"]
        colors, dashed = [ramp[i % len(ramp)] for i in range(len(rounds.columns))], ()
        if os.path.exists(os.path.join(RUN_DIR, "log.csv")):
            rounds["유전 알고리즘 AI (300세대 중 최고)"] = read_log(RUN_DIR)["validation"].max()
            colors.append("color-ink")
            dashed = ("유전 알고리즘 AI (300세대 중 최고)",)
        note_col, chart_col = st.columns([2, 3], gap="large")
        with chart_col:
            lines(rounds, colors, x_title="라운드 (0 = 계획자 플레이만 보고 배움)", y_title="처음 보는 판 평균 (초)",
                  dashed=dashed)
        with note_col:
            st.markdown(
                "유전 알고리즘 AI와 **똑같은 눈과 뇌**를, 이번에는 '계획자'를 선생님 삼아 지도학습(경사하강법)으로 "
                "학습시켰다 (`imitate.py`).\n\n"
                "- **0라운드 (행동 복제)**: 계획자가 플레이한 판에서 '이 장면 → 이 행동' 쌍을 모아 따라 배운다.\n"
                "- **1라운드부터 (DAgger)**: 계획자 판만 보고 배우면, 학생이 조금만 실수해도 한 번도 못 본 장면이 되어 "
                "무너진다. 그래서 학생이 직접 플레이하고, 학생이 마주친 장면마다 계획자에게 정답을 물어 데이터에 "
                "보탠 뒤 다시 배운다.\n"
                "- **선생님 행동만 정답**으로 가르치면 8초 정도밖에 못 버텼다. 센서를 41개로 늘리거나 뉴런을 64개로 "
                "늘려도 선생님과 일치율은 90%에서 멈췄다. 알고 보니 선생님 선택의 약 92%는 '둘 이상이 다 안전한' "
                "순간이라 고르기 나름이었다. 학생은 이 의미 없는 차이를 흉내 내느라 애쓰고, 안전한 길이 하나뿐인 "
                "'결정적 순간'을 놓쳤다.\n"
                "- **가장 오래 버티는 행동은 다 정답**으로 바꾸자 3배 이상 좋아졌다 (뉴런 64개: 약 27초). "
                "그래도 결정적 순간 정답률이 98%에서 멈춰, 한 판에 수백 번 오는 결정적 순간 중 몇 번은 틀리고 죽는다. "
                "'오래 살기'를 직접 점수로 쓰는 유전 알고리즘(약 38초)을 넘지는 못했다.")

    combos = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob("results/ga_from_imitate*/log.csv"))
    if combos and os.path.exists(os.path.join(RUN_DIR, "log.csv")):
        section_head("모방 학습 + 유전 알고리즘: 둘을 합치면?", "처음 보는 판 시험, 그때까지 최고, 초")
        speed = pd.DataFrame({ai_label(n): read_log(f"results/{n}")["validation"].cummax() for n in ["run"] + combos})
        speed = speed.rename(columns={"유전 알고리즘 AI": "유전 알고리즘만 (무작위 뇌에서 시작)"}).loc[:150]
        st.html(reading_html([("모방 학습 → 유전 알고리즘, 처음 보는 60판 평균", "44.2", "초 ± 1.4"),
                              ("유전 알고리즘만", "41.5", "초 ± 1.7")]))
        chart_col, note_col = st.columns([3, 2], gap="large")
        with chart_col:
            lines(speed, ["color-muted", "color-cool", "color-race-3", "color-race-6"][:len(speed.columns)],
                  y_title="처음 보는 판 시험, 그때까지 최고 (초)")
        with note_col:
            st.markdown(
                "모방 학습 AI를 출발점으로 유전 알고리즘을 150세대 더 돌렸다 "
                "(`python train.py --init results/imitate/best_brain.npz --mutation-scale 0.1 --mutation-rate 0.05`). "
                "모방 학습으로 만든 뇌는 가중치가 작아서, 돌연변이도 작게 해야 배운 것이 망가지지 않는다.\n\n"
                "- **훨씬 빨리 배운다**: 10세대 만에 약 38초 (무작위 뇌에서 시작하면 약 22초).\n"
                "- **더 꾸준하다**: 처음 보는 60판 중 가장 못한 10%가 31.5초 (유전 알고리즘만: 22.0초).\n"
                "- **평균은 조금 높지만 운 차이 정도다**: 44.2초 ± 1.4 vs 41.5초 ± 1.7. "
                "결국 둘 다 비슷한 높이(검증 약 48초)에서 멈췄다.")

    oracle_path = "results/oracle.csv"
    if os.path.exists(oracle_path):
        oc = pd.read_csv(oracle_path)
        keys = ["god", "planner"] + [c for c in oc.columns if c not in ("seed", "god", "planner")]
        who = {k: {"god": "신 (미래를 다 앎)", "planner": "계획자 (보이는 것만)"}.get(k, ai_label(k))
               for k in keys if k in oc and oc[k].notna().all()}
        section_head(f"AI는 얼마나 잘하는 걸까? {len(who)}선수 비교", "같은 판에서 버틴 시간, 초")
        st.html(reading_html([(f"{label} 평균", f"{oc[k].mean() / 60:.1f}", "초") for k, label in who.items()]))
        bars = pd.DataFrame([{"판": i + 1, "누가": label, "초": oc[k][i] / 60}
                             for k, label in who.items() for i in range(len(oc))])
        extra = iter(["color-race-3", "color-race-6", "color-race-2", "color-race-4"])
        palette = {label: {"god": "color-rule-2", "planner": "color-ink-2", "run": "color-cool"}.get(k) or next(extra)
                   for k, label in who.items()}
        chart = alt.Chart(bars).mark_bar(cornerRadiusEnd=1).encode(
            x=alt.X("판:O", title="판", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("누가:N", sort=list(who.values())),
            y=alt.Y("초:Q", title="버틴 시간 (초)", axis=alt.Axis(tickCount=5)),
            color=alt.Color("누가:N", sort=list(who.values()),
                            scale=alt.Scale(domain=list(who.values()), range=[tok(palette[v]) for v in who.values()]),
                            legend=alt.Legend(orient="bottom", title=None, labelLimit=0, columns=3, symbolType="square")),
            tooltip=["판", "누가", alt.Tooltip("초:Q", format=".1f")])
        show(chart, height=360)
        st.markdown(
            "- **신**: 똥은 플레이어가 어떻게 움직이든 똑같이 떨어지므로, 매 프레임 '서 있을 수 있는 모든 위치'를 "
            "따라가면 아무리 잘해도 죽는 순간을 정확히 계산할 수 있다. 아직 안 나온 똥까지 아는 '천장'이다 "
            "(333초에서 계산을 멈춤).\n"
            "- **계획자**: AI와 똑같이 화면에 보이는 똥만 알고, 매 프레임 1.5초 앞을 계산해서 움직인다.\n"
            "- 계획자가 유전 알고리즘 AI보다 훨씬 오래 버틴다 → AI가 못 보는 게 아니라, "
            "'보이는 정보를 잘 쓰는 법'을 다 배우지 못한 것이 한계다 (`oracle.py`).")
