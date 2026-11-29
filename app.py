"""
똥피하기 - 웹 버전 (Streamlit)

    streamlit run app.py

🎮 게임: 혼자 하기 / 학습된 AI와 대결
🧬 AI 성장 레이스: 1세대 ~ 마지막 세대 AI가 같은 똥을 동시에 피한다
📈 학습 그래프: 세대별 실력, 센서 실험 비교, 이론적 한계와 비교
"""
import glob
import os
import re

import altair as alt
import pandas as pd
import streamlit as st

from brain import Brain
from web_view import live_html, race_html

RUN_DIR = "results/run"
RANDOM_BASELINE = 253     # 무작위로 움직일 때 평균 생존 프레임 (plot.py와 같은 값)
BEST_IMITATION = "imitate64"   # 게임 상대·레이스에 쓰는 모방 학습 AI (시험 20판에서 가장 잘한 것)
BEST_COMBO = "ga_from_imitate"  # 모방 학습으로 시작해 유전 알고리즘으로 다듬은 AI (시험 60판에서 가장 잘한 것)

st.set_page_config(page_title="똥피하기", page_icon="💩", layout="wide")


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


def lines(df, colors=None, x_title="세대", y_title="초"):
    """확대/이동이 안 되는 고정 선 그래프 (발표 중 스크롤하다 그래프가 움직이지 않게)"""
    data = df.reset_index(names="x").melt("x", var_name="항목", value_name="y")
    color = alt.Color("항목:N", sort=list(df.columns), legend=alt.Legend(orient="bottom", title=None, labelLimit=0, columns=2),
                      scale=alt.Scale(domain=list(df.columns), range=colors) if colors else alt.Undefined)
    chart = alt.Chart(data).mark_line().encode(
        x=alt.X("x:Q", title=x_title, axis=alt.Axis(tickMinStep=1, format="d")),   # 세대·라운드는 정수
        y=alt.Y("y:Q", title=y_title), color=color,
        tooltip=[alt.Tooltip("항목:N"), alt.Tooltip("x:Q", title=x_title), alt.Tooltip("y:Q", title=y_title, format=".1f")])
    st.altair_chart(chart, use_container_width=True)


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


def opponents():
    """게임 상대로 고를 수 있는 AI: 유전 알고리즘 / 모방 학습 / 모방 학습 → 유전 알고리즘"""
    return ["run"] + [n for n in (BEST_IMITATION, BEST_COMBO) if os.path.exists(f"results/{n}/best_brain.npz")]


st.title("💩 똥피하기 AI")
tab_game, tab_race, tab_graph = st.tabs(["🎮 게임", "🧬 AI 성장 레이스", "📈 학습 그래프"])

# ---------------- 게임 ----------------
with tab_game:
    game, guide = st.columns([3, 2])
    with game:
        rival = st.radio("대결 상대", opponents(), format_func=ai_label, horizontal=True)
        st.iframe(live_html(load_brain(os.path.join("results", rival, "best_brain.npz"))), height=840)
    with guide:
        st.subheader("하는 법")
        st.markdown(
            "1. 위에서 **AI와 대결** 또는 **혼자 하기**를 고릅니다.\n"
            "2. 게임 화면을 **한 번 클릭**하면 시작합니다.\n"
            "3. 키보드 **← →**, 아래 **◀ ▶ 버튼**, 또는 화면을 **누른 채 끌어서** 움직입니다 (모바일 OK).\n"
            "4. **R** 또는 클릭으로 다시 시작합니다. 🔊 버튼으로 소리를 끌 수 있습니다.\n"
            "5. **10초마다 스테이지**가 올라가며 똥이 **커지고, 빨라지고, 더 자주** 떨어집니다.")
        st.markdown(
            "**AI와 대결**: 빨간 캐릭터가 학습된 AI, 노란 캐릭터가 나입니다. "
            "같은 똥을 피해서 더 오래 버틴 쪽이 이깁니다. "
            "AI 머리 위 칸들은 AI의 눈(센서)으로, 똥이 곧 떨어질 칸이 빨갛게 표시됩니다.")
        st.markdown(
            "**혼자 하기**: 8초마다 아이템이 떨어집니다. "
            "🛡️ = 3초 무적, ⏳ = 3초 동안 똥이 느려짐. 최고 기록이 브라우저에 저장됩니다.")
        st.markdown(
            "**AI 대결 + 아이템**: 위의 **🎁 아이템** 버튼으로 켜고 끕니다 (기본은 꺼짐 = 파이썬과 같은 규칙). "
            "대결에서는 🛡️ = 3초 무적, ⚡ = 3초 동안 1.5배 빠르게이고, 효과는 **먹은 사람만** 받습니다. "
            "AI는 아이템마다 **선호계수**를 매깁니다: 바로 위면 1, 160px 넘게 떨어졌거나 제때 닿을 수 없으면 0. "
            "선호계수가 그쪽 칸의 위험도보다 크면 따라가고, 아니면 원래대로 피합니다. "
            "빨간 점선과 '선호 0.72' 같은 숫자가 AI가 노리는 아이템입니다.")

# ---------------- AI 성장 레이스 ----------------
with tab_race:
    snaps = snapshots()
    if not snaps:
        st.info("세대별 AI가 없습니다. `python train.py`로 학습하면 results/run/gen_XXXX.npz가 생깁니다.")
    else:
        left, right = st.columns([3, 2])
        with right:
            st.subheader("세대마다 얼마나 똑똑해졌을까?")
            st.markdown(
                "유전 알고리즘 학습 중간중간의 '그 세대 최고 AI'를 저장해 두었다가, "
                "**똑같은 똥**을 동시에 피하게 했습니다. 오래 버틴 순으로 오른쪽 위에 순위가 나옵니다.\n\n"
                "후반 세대는 오래 버티니 위의 **x4, x8 배속** 버튼을 쓰세요. "
                "똥은 매번 무작위라 판마다 결과가 조금씩 다릅니다.")
            gens = [g for g, _ in snaps]
            picked = st.multiselect("레이스에 내보낼 세대", gens, default=gens,
                                    format_func=lambda g: f"{g}세대")
            with_imitate = BEST_IMITATION in opponents() and st.checkbox(
                "모방 학습 AI도 같이 달리기", help="같은 크기의 뇌로, 유전 알고리즘 대신 계획자를 따라 배운 AI")
            with_combo = BEST_COMBO in opponents() and st.checkbox(
                "모방 학습 → 유전 알고리즘 AI도 같이 달리기",
                help="모방 학습 AI를 출발점으로 유전 알고리즘 150세대를 더 돌린 AI")
            st.caption("AI의 눈과 뇌: " + load_brain(snaps[-1][1]).describe())
        with left:
            entries = [(f"{g}세대", load_brain(p)) for g, p in snaps if g in picked]
            if with_imitate:
                entries.append(("모방 학습", load_brain(f"results/{BEST_IMITATION}/best_brain.npz")))
            if with_combo:
                entries.append(("모방→유전", load_brain(f"results/{BEST_COMBO}/best_brain.npz")))
            if entries:
                st.iframe(race_html(entries), height=740)
            else:
                st.warning("세대를 하나 이상 골라 주세요.")

# ---------------- 학습 그래프 ----------------
with tab_graph:
    if os.path.exists(os.path.join(RUN_DIR, "log.csv")):
        st.subheader("세대별 실력 (생존 시간, 초)")
        df = read_log(RUN_DIR).rename(columns={"best": "그 세대 1등", "average": "평균",
                                               "median": "중앙값", "validation": "처음 보는 판 시험"})
        df["무작위로 움직이기"] = RANDOM_BASELINE / 60
        lines(df[["그 세대 1등", "처음 보는 판 시험", "평균", "무작위로 움직이기"]],
              ["#e53935", "#43a047", "#1e88e5", "#9e9e9e"])
        st.caption("'처음 보는 판 시험' = 그 세대 상위 AI를 학습 때 안 본 똥 패턴으로 다시 시험한 점수. "
                   "운 좋게 쉬운 판을 만난 AI를 걸러낸다.")

    exp_path = "results/experiments.csv"
    if os.path.exists(exp_path):
        st.subheader("실험: AI의 눈과 뇌를 바꾸면 더 잘할까?")
        ex = pd.read_csv(exp_path)
        chart = alt.Chart(ex).mark_bar(color="#1e88e5").encode(
            x=alt.X("mean_sec:Q", title="처음 보는 판 평균 생존 시간 (초)"),
            y=alt.Y("description:N", sort=None, title=None, axis=alt.Axis(labelLimit=0)),
            tooltip=[alt.Tooltip("description:N", title="설정"), alt.Tooltip("mean_sec:Q", title="평균(초)"),
                     alt.Tooltip("median_sec:Q", title="중앙값(초)")])
        text = chart.mark_text(align="left", dx=4, color="#888").encode(text=alt.Text("mean_sec:Q", format=".1f"))
        st.altair_chart(chart + text, use_container_width=True)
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
        st.subheader("모방 학습: 계획자를 따라 배우면?")
        rounds = pd.DataFrame({ai_label(n): pd.read_csv(f"results/{n}/log.csv").set_index("round")["validation"] / 60
                               for n in imitations})
        if os.path.exists(os.path.join(RUN_DIR, "log.csv")):
            rounds["유전 알고리즘 AI (300세대 중 최고)"] = read_log(RUN_DIR)["validation"].max()
        lines(rounds, x_title="라운드 (0 = 계획자 플레이만 보고 배움)", y_title="처음 보는 판 평균 (초)")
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
        st.subheader("모방 학습 + 유전 알고리즘: 둘을 합치면?")
        speed = pd.DataFrame({ai_label(n): read_log(f"results/{n}")["validation"].cummax() for n in ["run"] + combos})
        speed = speed.rename(columns={"유전 알고리즘 AI": "유전 알고리즘만 (무작위 뇌에서 시작)"}).loc[:150]
        lines(speed, ["#9e9e9e", "#e53935", "#8e24aa", "#fb8c00"][:len(speed.columns)],
              y_title="처음 보는 판 시험, 그때까지 최고 (초)")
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
        st.subheader(f"AI는 얼마나 잘하는 걸까? {len(who)}선수 비교")
        cols = [c for _ in range(0, len(who), 3) for c in st.columns(3)]   # 한 줄에 3명씩
        for col, (k, label) in zip(cols, who.items()):
            col.metric(f"{label} 평균", f"{oc[k].mean() / 60:.1f}초")
        bars = pd.DataFrame([{"판": i + 1, "누가": label, "초": oc[k][i] / 60}
                             for k, label in who.items() for i in range(len(oc))])
        extra = iter(["#43a047", "#00acc1", "#8e24aa", "#fb8c00"])
        palette = {label: {"god": "#bdbdbd", "planner": "#1e88e5", "run": "#e53935"}.get(k) or next(extra)
                   for k, label in who.items()}
        chart = alt.Chart(bars).mark_bar().encode(
            x=alt.X("판:O", title="판"), xOffset=alt.XOffset("누가:N", sort=list(who.values())),
            y=alt.Y("초:Q", title="버틴 시간 (초)"),
            color=alt.Color("누가:N", sort=list(who.values()),
                            scale=alt.Scale(domain=list(who.values()), range=[palette[v] for v in who.values()]),
                            legend=alt.Legend(orient="bottom", title=None, labelLimit=0, columns=2)),
            tooltip=["판", "누가", alt.Tooltip("초:Q", format=".1f")])
        st.altair_chart(chart, use_container_width=True)
        st.markdown(
            "- **신**: 똥은 플레이어가 어떻게 움직이든 똑같이 떨어지므로, 매 프레임 '서 있을 수 있는 모든 위치'를 "
            "따라가면 아무리 잘해도 죽는 순간을 정확히 계산할 수 있다. 아직 안 나온 똥까지 아는 '천장'이다 "
            "(333초에서 계산을 멈춤).\n"
            "- **계획자**: AI와 똑같이 화면에 보이는 똥만 알고, 매 프레임 1.5초 앞을 계산해서 움직인다.\n"
            "- 계획자가 유전 알고리즘 AI보다 훨씬 오래 버틴다 → AI가 못 보는 게 아니라, "
            "'보이는 정보를 잘 쓰는 법'을 다 배우지 못한 것이 한계다 (`oracle.py`).")
