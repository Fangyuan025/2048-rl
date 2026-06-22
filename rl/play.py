"""Load a trained agent and let it play by itself (terminal rendering); useful for checking.

Usage:
  python3 rl/play.py --agent rl/agent.npz            # play one game, render each step
  python3 rl/play.py --agent rl/agent.npz --games 100 --quiet   # run stats
"""

import argparse
import os
import time

import numpy as np

import game as G
from ntuple import NTupleNetwork
from train import best_action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=os.path.join(os.path.dirname(__file__), "agent.npz"))
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--quiet", action="store_true", help="stats only, no step-by-step render")
    ap.add_argument("--delay", type=float, default=0.08, help="seconds between steps when rendering")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    net = NTupleNetwork.load(args.agent)
    rng = np.random.default_rng(args.seed)

    scores, maxs = [], []
    for g in range(args.games):
        board = G.new_game(rng)
        score = 0
        while True:
            sel = best_action(net, board)
            if sel is None:           # no legal action = terminal
                break
            a, after, reward, _ = sel
            score += reward
            board = after.copy()
            G.add_random_tile(board, rng)
            if not args.quiet:
                os.system("clear")
                print(f"Game {g+1}   score {score}   max tile {G.max_tile_value(board)}")
                print(G.render(board))
                time.sleep(args.delay)
        scores.append(score)
        maxs.append(G.max_tile_value(board))
        if args.quiet:
            print(f"Game {g+1}  score {score}  max tile {G.max_tile_value(board)}", flush=True)
        else:
            os.system("clear")
            print(f"Game {g+1} over   score {score}   max tile {G.max_tile_value(board)}")
            print(G.render(board))

    if args.games > 1:
        print("\n==== stats ====")
        print(f"games {args.games}")
        print(f"avg score {sum(scores)/len(scores):.0f}   best score {max(scores)}")
        for thr in (512, 1024, 2048, 4096, 8192):
            rate = 100.0 * sum(1 for m in maxs if m >= thr) / len(maxs)
            print(f"reached {thr:>5}: {rate:5.1f}%")


if __name__ == "__main__":
    main()
