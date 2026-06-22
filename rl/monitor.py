"""Training monitor: notify when training is "fully done".

"Done" = any of:
  1) the training process exited on its own;
  2) converged: after FLOOR episodes, the recent avg-score relative gain < threshold
     (no longer improving meaningfully);
  3) ran for TIME_CAP hours (backstop, to finish by morning).

On done: gracefully stop training (SIGINT, which saves) -> re-export ai_weights.js ->
write TRAINING_DONE.txt -> pop a macOS desktop notification. Runs independently of any
Claude session.

Usage (background): nohup python3 rl/monitor.py > rl/monitor.log 2>&1 &
"""

import os
import re
import signal
import subprocess
import time

import numpy as np

from ntuple import NTupleNetwork
from export_web import export_net

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_LOG = os.path.join(HERE, "train.log")
AGENT = os.path.join(HERE, "agent.npz")
WEB_OUT = os.path.join(HERE, "..", "ai_weights.js")
DONE_FILE = os.path.join(HERE, "..", "TRAINING_DONE.txt")

FLOOR_EP = 250_000          # do not call it "converged" before this many episodes
TIME_CAP_HOURS = 8.0        # backstop: train at most this long
PLATEAU_BACK = 10           # compare against this many report windows ago (5000 eps each)
PLATEAU_REL = 0.02          # avg-score relative gain below this counts as converged
POLL_SEC = 120

REPORT_RE = re.compile(
    r"\[\s*(\d+)\]\s*avg\s*([\d.]+)\s*best\s*(\d+).*?>=1024\s*([\d.]+)%\s*>=2048\s*([\d.]+)%"
)


def find_train_pid():
    try:
        out = subprocess.check_output(["pgrep", "-f", "train.py --episodes"]).decode()
        pids = [int(x) for x in out.split()]
        return pids[0] if pids else None
    except subprocess.CalledProcessError:
        return None


def parse_reports():
    """Return [(ep, avg, max, r1024, r2048), ...]."""
    if not os.path.exists(TRAIN_LOG):
        return []
    rows = []
    with open(TRAIN_LOG, errors="ignore") as f:
        for line in f:
            m = REPORT_RE.search(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), int(m.group(3)),
                             float(m.group(4)), float(m.group(5))))
    return rows


def notify(title, msg):
    try:
        subprocess.run(["osascript", "-e",
                        f'display notification "{msg}" with title "{title}"'],
                       check=False)
    except Exception as e:
        print("notify failed:", e, flush=True)


def finish(reason):
    print(f"Training done: {reason}", flush=True)

    pid = find_train_pid()
    if pid:
        print(f"Sending SIGINT to training process {pid} (it will save)...", flush=True)
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        for _ in range(120):                 # wait up to 120s for it to save and exit
            time.sleep(1)
            if find_train_pid() is None:
                break

    # Re-export from the final checkpoint
    try:
        net = NTupleNetwork.load(AGENT)
        export_net(net, WEB_OUT)
        params = net.param_count()
    except Exception as e:
        print("final export failed:", e, flush=True)
        params = 0

    rows = parse_reports()
    last = rows[-1] if rows else None
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "===== 2048 AI training done =====",
        f"finished at: {ts}",
        f"reason: {reason}",
    ]
    if last:
        lines += [
            f"episodes: {last[0]:,}",
            f"recent avg score: {last[1]:,.0f}",
            f">=1024 rate: {last[3]:.1f}%",
            f">=2048 rate: {last[4]:.1f}%",
        ]
    lines += [
        f"params: {params:,}",
        "Re-exported ai_weights.js (refresh the browser to use the latest model).",
        "",
        "Continue training: cd rl && python3 train.py --resume agent.npz --episodes 5000000",
    ]
    with open(DONE_FILE, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    msg = "Training done and exported; refresh the browser to use the latest model"
    if last:
        msg = f">=2048 rate {last[4]:.0f}% - {last[0]:,} episodes - refresh the browser"
    notify("2048 AI training done", msg)


def main():
    start = time.time()
    print(f"Monitor started. Convergence: after {FLOOR_EP:,} eps, relative gain < "
          f"{PLATEAU_REL:.0%}; backstop {TIME_CAP_HOURS}h.", flush=True)
    while True:
        time.sleep(POLL_SEC)

        if find_train_pid() is None:
            finish("training process exited on its own")
            break

        elapsed_h = (time.time() - start) / 3600
        if elapsed_h >= TIME_CAP_HOURS:
            finish(f"reached the {TIME_CAP_HOURS}h backstop")
            break

        rows = parse_reports()
        if len(rows) > PLATEAU_BACK and rows[-1][0] >= FLOOR_EP:
            cur = rows[-1][1]
            prev = rows[-1 - PLATEAU_BACK][1]
            if prev > 0 and (cur - prev) / prev < PLATEAU_REL:
                finish(f"converged: avg-score relative gain over the last "
                       f"{PLATEAU_BACK*5000:,} eps was {(cur-prev)/prev:.1%} < {PLATEAU_REL:.0%}")
                break


if __name__ == "__main__":
    main()
