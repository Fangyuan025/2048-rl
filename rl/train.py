"""Train the N-tuple network for 2048 with TD(afterstate) learning.

Usage:
  python3 rl/train.py --episodes 200000 --alpha 0.1 --out rl/agent.npz
  python3 rl/train.py --resume rl/agent.npz --episodes 1000000   # continue training
Ctrl-C is handled and saves before exiting.
"""

import argparse
import os
import signal
import time

import numpy as np

import game as G
from ntuple import NTupleNetwork


def best_action(net, board):
    """Pick the highest-value legal action on `board`.

    Return (action, afterstate, reward, v_after); v_after = V(afterstate).
    Return None if there is no legal action.
    """
    best = None
    best_score = -1e18
    for a in G.ACTIONS:
        after, reward, moved = G.afterstate(board, a)
        if not moved:
            continue
        v = net.value(after)
        s = reward + v
        if s > best_score:
            best_score = s
            best = (a, after, reward, v)
    return best


def play_episode(net, rng, alpha, learn=True):
    """Play one full game; apply TD updates when learn=True.
    Return (score, max_tile_value, steps)."""
    board = G.new_game(rng)
    score = 0
    steps = 0

    cur = best_action(net, board)        # first move
    if cur is None:
        return 0, G.max_tile_value(board), 0
    score += cur[2]

    while True:
        _, after, _, v_after = cur
        next_board = after.copy()
        G.add_random_tile(next_board, rng)
        steps += 1

        nxt = best_action(net, next_board)
        if nxt is None:                  # no legal move in the next state = terminal
            if learn:
                net.update(after, alpha * (0.0 - v_after))   # terminal target is 0
            board = next_board
            break

        score += nxt[2]
        if learn:
            # TD(afterstate): V(after) <- V(after) + a*(r_next + V(after_next) - V(after))
            target = nxt[2] + nxt[3]
            net.update(after, alpha * (target - v_after))
        cur = nxt

    return score, G.max_tile_value(board), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200000)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "agent.npz"))
    ap.add_argument("--resume", default=None, help="continue training from an existing .npz")
    ap.add_argument("--report-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    if args.resume and os.path.exists(args.resume):
        net = NTupleNetwork.load(args.resume)
        print(f"Loaded {args.resume} to continue training, {net.param_count():,} params")
    else:
        net = NTupleNetwork()
        print(f"New network: {len(net.shapes)} shapes, {net.param_count():,} params, "
              f"{net.num_lookups} lookups/state")

    stop = {"flag": False}

    def handler(sig, frame):
        print("\nInterrupt received, saving and exiting...")
        stop["flag"] = True

    signal.signal(signal.SIGINT, handler)

    scores, maxs = [], []
    tile_counter = {}
    t0 = time.time()
    total_steps = 0

    for ep in range(1, args.episodes + 1):
        score, mx, steps = play_episode(net, rng, args.alpha, learn=True)
        scores.append(score)
        maxs.append(mx)
        total_steps += steps
        tile_counter[mx] = tile_counter.get(mx, 0) + 1

        if ep % args.report_every == 0:
            window = scores[-args.report_every:]
            wmax = maxs[-args.report_every:]
            avg = sum(window) / len(window)
            mxsc = max(window)
            rate2048 = 100.0 * sum(1 for m in wmax if m >= 2048) / len(wmax)
            rate1024 = 100.0 * sum(1 for m in wmax if m >= 1024) / len(wmax)
            sps = total_steps / (time.time() - t0)
            best_tile = max(wmax)
            print(f"[{ep:>8}] avg {avg:8.0f}  best {mxsc:6} | "
                  f">=1024 {rate1024:5.1f}%  >=2048 {rate2048:5.1f}%  max-tile {best_tile:5} | "
                  f"{sps:,.0f} steps/s", flush=True)

        if ep % args.save_every == 0 or stop["flag"]:
            net.save(args.out)
            if not stop["flag"]:
                print(f"  -> saved {args.out}", flush=True)

        if stop["flag"]:
            break

    net.save(args.out)
    print(f"Training finished, saved {args.out}")
    # Summary: distribution of the per-game max tile
    print("Max-tile distribution:", dict(sorted(tile_counter.items())))


if __name__ == "__main__":
    main()
