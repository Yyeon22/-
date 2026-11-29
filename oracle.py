"""
AI는 얼마나 잘하고 있는 걸까? 세 선수를 같은 판에서 비교한다.

1) 신 (god): 앞으로 떨어질 똥까지 '미래를 다 안다' = 이 게임의 이론적 한계.
   똥은 플레이어가 어떻게 움직이든 seed만으로 똑같이 떨어진다.
   그래서 프레임마다 "지금 내가 서 있을 수 있는 모든 x 위치"를 계속 따라가면
   (왼쪽/정지/오른쪽 세 갈래로 퍼뜨리고, 똥에 맞는 위치는 지우고)
   살 수 있는 위치가 하나도 안 남는 순간이 '아무리 잘해도 죽는 순간'이 된다.
2) 계획자 (planner): AI와 똑같이 '지금 화면에 보이는 똥'만 안다 (새로 나올 똥은 모름).
   매 프레임 세 행동(정지/왼쪽/오른쪽)마다 위와 같은 계산으로 1.5초 앞을 내다보고
   가장 오래, 가장 넓게 살아남는 행동을 고른다. = 같은 정보로 얼마나 잘할 수 있나.
3) AI들: results/이름/best_brain.npz (run = 유전 알고리즘, imitate = 모방 학습 …)

    python oracle.py                                   # 20판: 신 vs 유전 알고리즘 AI
    python oracle.py --planner --brains run imitate    # 계획자, 모방 학습 AI도 같이 (계획자는 느림)
결과는 results/oracle.csv 에 저장된다 (웹 '학습 그래프' 탭, plot.py에서 사용).
이미 계산한 신/계획자 점수가 같은 판에 있으면 다시 계산하지 않고 그대로 쓴다 (--fresh로 새로 계산).
"""
import argparse
import csv
import os

import numpy as np

from brain import Brain
from game import LEFT, PLAYER_SPEED, PLAYER_W, RIGHT, STAY, WIDTH, Game, Player

TEST_SEED = 10_000        # watch.py --test 와 같은 판
MAX_FRAMES = 20_000
PLAN_FRAMES = 90          # 계획자가 내다보는 길이 (1.5초)

HX, HY, HW, HH = Player().hitbox()          # 판정 상자 (x만 바뀐다)
DX = HX - int(Player().x)                   # 캐릭터 x → 판정 상자 x 차이
MOVES = np.array([-PLAYER_SPEED, 0, PLAYER_SPEED])
X_MAX = WIDTH - PLAYER_W


def spread(xs):
    """한 프레임 뒤에 있을 수 있는 위치들 (왼쪽/정지/오른쪽)"""
    return np.unique(np.clip((xs[:, None] + MOVES).ravel(), 0, X_MAX))


def survivors(xs, boxes):
    """똥 판정 상자들(boxes)에 안 맞는 위치만 남긴다. game.py의 Player.hitbox()/overlaps()와 같은 판정."""
    boxes = [b for b in boxes if HY < b[1] + b[3] and b[1] < HY + HH]   # 내 높이와 겹치는 똥만
    if not boxes:
        return xs
    b = np.array(boxes)
    ax = xs + DX
    hit = (ax[:, None] < b[:, 0] + b[:, 2]) & (b[:, 0] < ax[:, None] + HW)
    return xs[~hit.any(axis=1)]


def god_score(seed, max_frames=MAX_FRAMES):
    """seed 판에서 미래를 다 알 때 버틸 수 있는 최대 프레임 수"""
    game = Game(n_players=0, seed=seed)            # 똥만 떨어지는 판
    xs = np.array([int(Player().x)])               # 지금 서 있을 수 있는 x 위치들
    while game.frame < max_frames:
        game.step([])
        xs = survivors(spread(xs), [p.hitbox() for p in game.poops])
        if len(xs) == 0:
            return game.frame - 1                  # 이번 프레임에 모든 위치가 죽음
    return max_frames


def plan(game, x, horizon=PLAN_FRAMES):
    """화면에 보이는 똥만 보고 고른 행동. 보이는 똥은 지금 속도 그대로 떨어진다고 계산한다."""
    keys = action_keys(game, x, horizon)
    return max((STAY, LEFT, RIGHT), key=lambda a: keys[a])   # 동점이면 정지 > 왼쪽 > 오른쪽 순


def action_keys(game, x, horizon=PLAN_FRAMES):
    """행동마다 (그 행동을 하면 최대 몇 프레임 버티나, 그때 갈 수 있는 위치 수). 인덱스 = STAY/LEFT/RIGHT"""
    poops = [(p.x, p.y, p.size, p.speed) for p in game.poops]
    keys = [None] * 3
    for action, first in ((STAY, 0), (LEFT, -PLAYER_SPEED), (RIGHT, PLAYER_SPEED)):
        xs = np.array([min(max(x + first, 0), X_MAX)])
        lasted = 0
        for t in range(1, horizon + 1):
            if t > 1:
                xs = spread(xs)
            boxes = [(int(px + 4), int(py + v * t + 6), int(s - 8), int(s - 8)) for px, py, s, v in poops]
            xs = survivors(xs, boxes)
            if len(xs) == 0:
                break
            lasted = t
        keys[action] = (lasted, len(xs))           # 오래 살수록, 갈 수 있는 곳이 많을수록 좋다
    return keys


def safe_actions(keys):
    """가장 오래 버티는 행동들 = '안전한 행동' (여러 개일 수 있다). [정지, 왼쪽, 오른쪽] 0/1 목록"""
    longest = max(k[0] for k in keys)
    return [int(k[0] == longest) for k in keys]


def play(seed, choose, max_frames=MAX_FRAMES):
    game = Game(1, seed=seed)
    while not game.all_dead() and game.frame < max_frames:
        game.step([choose(game, game.players[0])])
    return game.players[0].score


def load_previous(path, seeds):
    """전에 계산한 oracle.csv에서 같은 판의 신/계획자 점수를 꺼낸다 (오래 걸리니까 재사용)"""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = {int(r["seed"]): r for r in csv.DictReader(f)}
    return {s: rows[s] for s in seeds if s in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--brains", nargs="*", default=["run"], help="비교할 AI들 (results/ 안의 폴더 이름)")
    ap.add_argument("--planner", action="store_true", help="'보이는 것만 아는 계획자'도 측정 (느림)")
    ap.add_argument("--fresh", action="store_true", help="전에 계산한 신/계획자 점수를 쓰지 않고 새로 계산")
    args = ap.parse_args()

    out = os.path.join("results", "oracle.csv")
    seeds = [TEST_SEED + i for i in range(args.games)]
    prev = {} if args.fresh else load_previous(out, seeds)
    brains = {name: Brain.load(os.path.join("results", name, "best_brain.npz")) for name in args.brains}
    columns = ["god"] + (["planner"] if args.planner else []) + list(brains)
    rows = []
    for i, seed in enumerate(seeds):
        old = prev.get(seed, {})
        row = {"seed": seed}
        row["god"] = int(old["god"]) if old.get("god") else god_score(seed)
        if args.planner:
            row["planner"] = int(old["planner"]) if old.get("planner") else play(seed, lambda g, p: plan(g, p.x))
        for name, brain in brains.items():
            row[name] = play(seed, lambda g, p, b=brain: b.act(b.observe(g, p)))
        rows.append(row)
        print(f"{i + 1:2d}판: " + " | ".join(f"{c} {row[c] / 60:5.1f}초" for c in columns), flush=True)

    print()
    for c in columns:
        print(f"{c:12s} 평균 {np.mean([r[c] for r in rows]) / 60:6.1f}초")
    os.makedirs("results", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed"] + columns)
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
