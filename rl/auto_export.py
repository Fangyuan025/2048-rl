"""Watch agent.npz and re-export ai_weights.js whenever a new checkpoint appears.

This keeps the browser AI on the latest model while training, with no manual steps.
Usage (background): nohup python3 rl/auto_export.py > rl/auto_export.log 2>&1 &
"""

import os
import time

from ntuple import NTupleNetwork
from export_web import export_net

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT = os.path.join(HERE, "agent.npz")
OUT = os.path.join(HERE, "..", "ai_weights.js")


def main():
    last_mtime = None
    print(f"Watching {AGENT}, re-exporting to {os.path.abspath(OUT)} on change", flush=True)
    while True:
        try:
            if os.path.exists(AGENT):
                m = os.path.getmtime(AGENT)
                if m != last_mtime:
                    time.sleep(2)                      # let the write settle
                    if os.path.getmtime(AGENT) == m:   # stable for 2s before reading
                        net = NTupleNetwork.load(AGENT)
                        n = export_net(net, OUT)
                        last_mtime = m
                        ts = time.strftime("%H:%M:%S")
                        print(f"[{ts}] re-exported ai_weights.js ({n/1e6:.1f} MB, "
                              f"{net.param_count():,} params)", flush=True)
        except Exception as e:
            print(f"export failed, will retry: {e}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
