# 2048 + Reinforcement Learning AI

Train, from scratch, an AI that is good at 2048 — then watch it **play by itself in the browser**,
or go **head-to-head against it**. Pure CPU, no GPU, no deep-learning framework — just numpy.

> After ~8 hours of training on a single Apple Silicon process (160k games, ~12,000 steps/s),
> the final model **reaches 2048 in 88% of games and 4096 in 64%**.

## Results

Final model, evaluated over 300 games (greedy, no learning):

| Metric | Value |
|--------|-------|
| Average score | 53,874 |
| Best score | 119,336 |
| Reached 512 | 99.7% |
| Reached 1024 | 98.3% |
| **Reached 2048** | **88.3%** |
| Reached 4096 | 64.3% |
| Reached 8192 | 0.7% |

Training progress (each row is a window of ~5000 games, pure CPU):

| Episodes | Avg score | ≥1024 | ≥2048 | Max tile in window |
|----------|-----------|-------|-------|--------------------|
| 5,000 | 15,204 | 66.0% | 16.4% | 4096 |
| 25,000 | 37,076 | 95.8% | 81.1% | 8192 |
| 45,000 | 47,780 | 97.0% | 88.2% | 8192 |
| 85,000 | 54,966 | 97.6% | 90.1% | 8192 |
| 125,000 | 56,014 | 97.3% | 90.2% | 8192 |
| 160,000 | 56,813 | 97.5% | 89.9% | 8192 |

The bundled `agent.npz` / `ai_weights.js` are this 160k-episode model.

## Watch the AI play

1. **Double-click `start.command`** (macOS: starts a local server and opens the browser).
   Or run `python3 -m http.server 8000` in this folder and open http://localhost:8000/2048.html .
2. Click the **🤖 AI auto-play** button — the AI plays step by step with the existing animations.
   The dropdown next to it sets the speed (Slow / Normal / Fast / Turbo).
3. The AI keeps playing past 2048 until it gets stuck, then auto-restarts.

> ⚠️ **Do not open `2048.html` directly via `file://`**: browsers (Safari in particular) block a
> `file://` page from loading the local `ai_weights.js`, which shows a "weights not found" hint.
> Use the local-server method above.

## Versus mode

Click **⚔️ Versus AI** on the main page (or open `versus.html`):

- Two boards side by side, **same opening**; you control the left one, and every valid move you make
  triggers one AI move on the right.
- After that each board spawns its own random tiles. When one side runs out of moves, the other
  **plays on to the end**, then final scores are compared.
- Side by side on wide screens, stacked on narrow ones. Versus uses the same `ai_weights.js`,
  so the stronger the training, the stronger the opponent.

## How it works

The strongest lightweight RL approach for 2048: **an N-tuple network with temporal-difference
(TD afterstate) learning**.

- **N-tuple network**: define a few tuple "shapes" (sets of cells) as features; each shape has a
  weight table indexed by its cells' tile exponents. Board value = sum of weights over all shapes
  and all of their symmetric variants. Sharing one table across the 8 dihedral symmetries covers the
  whole board with few parameters.
- **TD(afterstate) learning**: learn the value `V(s')` of the deterministic state right after a move
  (before the random tile spawns), with `V(s') ← V(s') + α·(r' + V(s'') − V(s'))`. This is the most
  effective learning rule for 2048.
- **Decision**: each step picks the direction maximizing `immediate reward + V(afterstate)`.

Default network: 4 × 5-tuple + 2 × 4-tuple, ~4.3M parameters, ~22MB exported — small enough to ship
to the browser while reliably reaching 2048 and often 4096. The Python and browser value functions
were cross-checked with node and match bit-for-bit.

## Layout

| File | Purpose |
|------|---------|
| `2048.html` | The game + "AI auto-play" + entry to "Versus AI" |
| `versus.html` | Versus mode: same opening, you move then the AI moves, compare final scores |
| `start.command` | macOS double-click launcher (starts a local server and opens the game) |
| `ai_weights.js` | Exported model weights (auto-generated, do not edit) |
| `rl/game.py` | 2048 environment (rules identical to the web version, row-lookup accelerated) |
| `rl/ntuple.py` | N-tuple network value function |
| `rl/train.py` | TD training entry point (resume + Ctrl-C safe save) |
| `rl/play.py` | Load a model and self-play in the terminal / run stats |
| `rl/export_web.py` | Export a model to `ai_weights.js` |
| `rl/auto_export.py` | Watch checkpoints and re-export automatically |
| `rl/monitor.py` | Stop on convergence/timeout, then export + desktop notification |
| `rl/agent.npz` | Trained model weights (usable for resuming) |

## Train it yourself

```bash
cd rl

# Train from scratch (saves agent.npz periodically)
python3 train.py --episodes 1000000 --alpha 0.1 --out agent.npz

# Resume training (continue from an existing model; longer = stronger)
python3 train.py --resume agent.npz --episodes 5000000

# Keep the browser weights fresh while training (in another terminal)
python3 auto_export.py

# Watch the AI self-play one game in the terminal
python3 play.py --agent agent.npz

# No rendering: run 300 games and report achievement rates
python3 play.py --agent agent.npz --games 300 --quiet

# Manually export for the browser
python3 export_web.py --agent agent.npz --out ../ai_weights.js
```

Each window the trainer prints: avg score, best score, ≥1024 / ≥2048 rate, max tile, steps/s.
Longer training is stronger; Ctrl-C any time (it saves first), then `--resume` to continue.

Requirements: Python 3 + numpy (`pip3 install numpy`). node is only used to cross-check weights, not required.
