"""
모방 학습: '계획자'를 선생님으로 삼아 신경망이 따라 배우게 한다.

선생님 = oracle.py의 계획자. AI와 똑같이 화면에 보이는 똥만 알고, 매 프레임 1.5초 앞을 계산해서 움직인다.
학생   = 유전 알고리즘 AI와 똑같은 눈(센서)과 뇌(작은 신경망). → '같은 뇌, 다른 배우는 방법' 비교

1) 행동 복제: 선생님이 플레이한 판에서 (AI 눈으로 본 것, 선생님이 고른 행동) 쌍을 모아
   '이 장면에서는 이 행동' 문제를 푸는 지도학습(경사하강법)으로 신경망을 학습시킨다.
2) DAgger: 선생님 판만 보고 배우면, 학생이 조금만 실수해도 한 번도 못 본 장면이 되어 무너진다.
   그래서 학생이 직접 플레이하게 하고, 학생이 마주친 장면마다 선생님에게 '여기선 뭐가 정답?'을 물어
   데이터에 보탠 뒤 다시 학습한다. 이걸 몇 라운드 반복한다.
3) 무엇을 정답으로 칠까 (--target)
   teacher: 선생님이 고른 행동 하나만 정답. 그런데 선생님 선택의 약 92%는 '둘 이상이 다 안전한' 순간이라
            사실상 고르기 나름이다. 학생은 이 의미 없는 차이를 흉내 내느라 애쓰고, 진짜 중요한 8%를 놓친다.
   safe   : 가장 오래 버티는 행동은 전부 정답 (기본). 자유로운 순간엔 벌점이 없고,
            안전한 길이 하나뿐인 '결정적 순간'에만 강한 신호가 남는다.

    python imitate.py                              # 뉴런 12개 (유전 알고리즘 AI와 같은 크기) → results/imitate/
    python imitate.py --hidden 64 --name imitate64 # 뇌를 키우면?
    python imitate.py --target teacher --name imitate_teacher   # 선생님 행동 하나만 정답으로
신경망과 학습(경사하강법, Adam)도 numpy로 직접 구현했다.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from brain import Brain, Eye, make_offsets, observe
from game import Game
from oracle import action_keys, safe_actions
from train import VALIDATION_SEED

DATA_SEED = 200_000        # 모방 학습 데이터용 판 (학습·검증·시험 판과 겹치지 않게)


def collect(job):
    """한 판을 플레이하며 (눈으로 본 것, 선생님의 정답 행동)을 모은다.
    weights가 None이면 선생님이 직접 플레이, 아니면 학생이 플레이하고 선생님은 정답만 알려준다."""
    weights, eye, seed, max_frames = job
    student = Brain(None, weights, eye) if weights is not None else None
    game = Game(1, seed=seed)
    player = game.players[0]
    obs, labels, safes = [], [], []
    while not game.all_dead() and game.frame < max_frames:
        o = observe(game, player, eye)
        keys = action_keys(game, player.x)
        answer = max(range(3), key=lambda a: keys[a])     # 선생님이 고르는 행동 (oracle.plan과 같음)
        obs.append(o)
        labels.append(answer)
        safes.append(safe_actions(keys))                  # 가장 오래 버티는 행동들
        game.step([student.act(o) if student else answer])
    return np.array(obs), np.array(labels), np.array(safes, dtype=float), player.score


def play_score(job):
    """학생 혼자 플레이한 점수 (검증용, 선생님 계산 없이 빠르게)"""
    weights, eye, seed, max_frames = job
    brain = Brain(None, weights, eye)
    game = Game(1, seed=seed)
    while not game.all_dead() and game.frame < max_frames:
        game.step([brain.act(brain.observe(game, game.players[0]))])
    return game.players[0].score


# ---------------- 신경망 지도학습 (numpy로 직접) ----------------
def init_weights(n_in, n_hidden, rng):
    return {"w1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden)), "b1": np.zeros(n_hidden),
            "w2": rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, 3)), "b2": np.zeros(3)}


def forward(w, x):
    h = np.tanh(x @ w["w1"] + w["b1"])                   # Brain.act()와 같은 계산
    logits = h @ w["w2"] + w["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return h, p / p.sum(axis=1, keepdims=True)            # softmax: 행동마다 '정답일 확률'


def fit(w, x, ok, epochs, rng, lr=3e-3, batch=256):
    """ok[i] = 장면 i에서 정답으로 치는 행동들 (0/1, 3칸).
    '정답 행동들의 확률 합'을 높이도록(= -log 합을 줄이도록) Adam 경사하강법으로 학습한다.
    정답이 하나뿐이면 보통의 교차 엔트로피와 같다."""
    m = {k: np.zeros_like(v) for k, v in w.items()}
    v = {k: np.zeros_like(val) for k, val in w.items()}
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            xb, okb = x[idx], ok[idx]
            h, p = forward(w, xb)
            q = p * okb
            q /= q.sum(axis=1, keepdims=True) + 1e-12     # 정답 행동들 사이에서의 비율
            d_logits = (p - q) / len(xb)                  # -log(정답 확률 합)의 기울기
            d_h = (d_logits @ w["w2"].T) * (1 - h ** 2)   # tanh의 기울기
            grads = {"w2": h.T @ d_logits, "b2": d_logits.sum(0), "w1": xb.T @ d_h, "b1": d_h.sum(0)}
            t += 1
            for k in w:                                   # Adam
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                w[k] = w[k] - lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    _, p = forward(w, x)
    pick = p.argmax(axis=1)
    return ok[np.arange(len(x)), pick]                    # 장면마다 정답을 골랐는지 (0/1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=12, help="은닉층 뉴런 수 (유전 알고리즘 AI와 같은 12가 기본)")
    ap.add_argument("--sensors", type=int, default=9)
    ap.add_argument("--spacing", type=int, default=30)
    ap.add_argument("--soft", type=int, default=15)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--target", choices=["safe", "teacher"], default="safe",
                    help="safe = 가장 오래 버티는 행동은 다 정답, teacher = 선생님이 고른 행동 하나만 정답")
    ap.add_argument("--rounds", type=int, default=8, help="DAgger 라운드 수 (0이면 행동 복제만)")
    ap.add_argument("--games", type=int, default=24, help="라운드마다 데이터를 모을 판 수")
    ap.add_argument("--epochs", type=int, default=8, help="라운드마다 전체 데이터를 몇 번 훑을지")
    ap.add_argument("--val-games", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=9000)
    ap.add_argument("--workers", type=int, default=0, help="동시에 돌릴 CPU 수 (0 = 자동)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="imitate")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    eye = Eye(make_offsets(args.sensors, args.spacing), 60, args.soft, not args.no_memory)
    out_dir = os.path.join("results", args.name)
    os.makedirs(out_dir, exist_ok=True)
    pool = ProcessPoolExecutor(args.workers or os.cpu_count() or 1)
    val_seeds = [VALIDATION_SEED + i for i in range(args.val_games)]   # train.py와 같은 검증 판

    w = init_weights(eye.n_inputs, args.hidden, rng)
    print("학생:", Brain(None, w, eye).describe(), flush=True)
    xs, ys, safes, log, best_val = [], [], [], [], -1.0
    next_seed = DATA_SEED
    for rnd in range(args.rounds + 1):
        t0 = time.time()
        seeds = list(range(next_seed, next_seed + args.games))
        next_seed += args.games
        teacher_plays = rnd == 0                          # 0라운드는 선생님이 플레이 (행동 복제)
        jobs = [(None if teacher_plays else w, eye, s, args.max_frames) for s in seeds]
        played = []
        for o, y, safe, score in pool.map(collect, jobs):
            xs.append(o)
            ys.append(y)
            safes.append(safe)
            played.append(score)
        x_all, y_all, safe_all = np.concatenate(xs), np.concatenate(ys), np.concatenate(safes)
        teacher_ok = np.eye(3)[y_all]                     # 선생님 행동 하나만 정답
        ok = safe_all if args.target == "safe" else teacher_ok

        fit(w, x_all, ok, args.epochs, rng)
        _, p = forward(w, x_all)
        agree = float((p.argmax(axis=1) == y_all).mean())            # 선생님과 같은 행동
        critical = safe_all.sum(axis=1) == 1                          # 안전한 행동이 하나뿐인 순간
        safe_rate = float(safe_all[np.arange(len(x_all)), p.argmax(axis=1)].mean())
        crit_rate = float(safe_all[critical][np.arange(critical.sum()), p.argmax(axis=1)[critical]].mean())
        val = np.mean(list(pool.map(play_score, [(w, eye, s, args.max_frames) for s in val_seeds])))
        who = "선생님" if teacher_plays else "학생"
        print(f"라운드 {rnd} | {who}이 {len(seeds)}판 플레이 (평균 {np.mean(played) / 60:5.1f}초) "
              f"| 데이터 {len(y_all):7d}개 | 선생님과 일치 {agree * 100:4.1f}% "
              f"| 안전한 행동 {safe_rate * 100:4.1f}% | 결정적 순간({critical.mean() * 100:3.1f}%) 정답 {crit_rate * 100:4.1f}% "
              f"| 검증 {val / 60:5.1f}초 | {time.time() - t0:4.0f}초 걸림", flush=True)
        log.append((rnd, len(y_all), round(agree, 4), round(safe_rate, 4), round(crit_rate, 4),
                    round(val, 1), round(float(np.mean(played)), 1)))
        if val > best_val:
            best_val = val
            Brain(None, {k: v.copy() for k, v in w.items()}, eye).save(os.path.join(out_dir, "best_brain.npz"))
        with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["round", "samples", "agreement", "safe_rate", "critical_rate", "validation", "played"])
            wr.writerows(log)
    pool.shutdown()
    print(f"저장: {out_dir}/best_brain.npz (검증 최고 {best_val / 60:.1f}초), {out_dir}/log.csv")


if __name__ == "__main__":
    main()
