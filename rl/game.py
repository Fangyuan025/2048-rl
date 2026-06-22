"""2048 game environment (rules identical to 2048.html).

The board is stored as exponents: 0=empty, 1=tile 2, 2=tile 4, ..., e=tile 2^e.
Merge reward = the real value of the merged tile (two 2s make a 4 -> +4), same as the web version.

For speed, moves use a precomputed per-row lookup table (the classic 2048 optimization).
"""

import numpy as np

SIZE = 4

# Action ids
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = (UP, DOWN, LEFT, RIGHT)


def _slide_left_exps(row):
    """Slide+merge one row (4 exponents) to the left; return (new_row, reward). Same as html slideRow."""
    tiles = [x for x in row if x != 0]
    res = []
    reward = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            merged = tiles[i] + 1            # exponent + 1
            res.append(merged)
            reward += (1 << merged)          # real value 2^merged
            i += 2
        else:
            res.append(tiles[i])
            i += 1
    while len(res) < SIZE:
        res.append(0)
    return res, reward


# Precompute: encode a row into a 16-bit key (4 bits/cell, exponent 0..15),
# look up the left-slide result and its reward.
_LEFT_RESULT = np.zeros(1 << 16, dtype=np.uint16)
_LEFT_REWARD = np.zeros(1 << 16, dtype=np.int32)


def _build_tables():
    for key in range(1 << 16):
        row = [(key >> (4 * i)) & 0xF for i in range(SIZE)]
        res, reward = _slide_left_exps(row)
        out = 0
        for i in range(SIZE):
            out |= (res[i] & 0xF) << (4 * i)
        _LEFT_RESULT[key] = out
        _LEFT_REWARD[key] = reward


_build_tables()


def _row_to_key(row):
    return (int(row[0]) & 0xF) | ((int(row[1]) & 0xF) << 4) | \
           ((int(row[2]) & 0xF) << 8) | ((int(row[3]) & 0xF) << 12)


def _key_to_row(key, out):
    out[0] = key & 0xF
    out[1] = (key >> 4) & 0xF
    out[2] = (key >> 8) & 0xF
    out[3] = (key >> 12) & 0xF


def afterstate(board, action):
    """Slide+merge only (no new tile); return (new_board, reward, changed).

    The new board is a 4x4 uint8 numpy array (same shape as the input).
    """
    b = board
    if action == LEFT:
        work = b
        flip = False
        transpose = False
    elif action == RIGHT:
        work = b[:, ::-1]
        flip = True
        transpose = False
    elif action == UP:
        work = b.T
        flip = False
        transpose = True
    elif action == DOWN:
        work = b.T[:, ::-1]
        flip = True
        transpose = True
    else:
        raise ValueError(action)

    res = np.empty((SIZE, SIZE), dtype=np.uint8)
    reward = 0
    tmp = [0, 0, 0, 0]
    for r in range(SIZE):
        key = _row_to_key(work[r])
        nk = int(_LEFT_RESULT[key])
        reward += int(_LEFT_REWARD[key])
        _key_to_row(nk, tmp)
        res[r, 0] = tmp[0]; res[r, 1] = tmp[1]; res[r, 2] = tmp[2]; res[r, 3] = tmp[3]

    # Rotate the result back to the original orientation
    if flip:
        res = res[:, ::-1]
    if transpose:
        res = res.T
    res = np.ascontiguousarray(res)
    moved = not np.array_equal(res, board)
    return res, reward, moved


def legal_actions(board):
    out = []
    for a in ACTIONS:
        _, _, moved = afterstate(board, a)
        if moved:
            out.append(a)
    return out


def is_terminal(board):
    return len(legal_actions(board)) == 0


def empty_cells(board):
    rs, cs = np.where(board == 0)
    return list(zip(rs.tolist(), cs.tolist()))


def add_random_tile(board, rng):
    """Place one new tile in place: 90% a 2 (exp 1), 10% a 4 (exp 2). Return (r,c) or None."""
    empties = empty_cells(board)
    if not empties:
        return None
    r, c = empties[rng.integers(len(empties))]
    board[r, c] = 1 if rng.random() < 0.9 else 2
    return (r, c)


def new_game(rng):
    board = np.zeros((SIZE, SIZE), dtype=np.uint8)
    add_random_tile(board, rng)
    add_random_tile(board, rng)
    return board


def max_tile_value(board):
    return int(1 << int(board.max())) if board.max() > 0 else 0


def render(board):
    """Pretty-print to the terminal."""
    lines = []
    lines.append("+------" * SIZE + "+")
    for r in range(SIZE):
        cells = []
        for c in range(SIZE):
            v = int(board[r, c])
            cells.append("      " if v == 0 else f"{(1 << v):^6}")
        lines.append("|" + "|".join(cells) + "|")
        lines.append("+------" * SIZE + "+")
    return "\n".join(lines)
