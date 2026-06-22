"""N-tuple network value function + TD(afterstate) learning.

Idea: define a few tuple "shapes" (sets of cells on the board); each shape has one weight
table indexed by the exponents of its cells. The board value = sum of weights over all
shapes and all of their symmetric variants.

By sharing one weight table across the 8 dihedral symmetries of a shape, a handful of shapes
covers the whole board with few parameters. When exporting to the browser, the cell
coordinates of every variant are exported too, so the JS side only does table lookups and
never recomputes symmetries -- keeping both value functions identical.
"""

import numpy as np

N = 4  # board side length

# Default shape set: 4 x 5-tuple + 2 x 4-tuple.
# All use symbols=16 (exponents 0..15, tiles up to 32768); ~4.3M float32 params (~17MB),
# small enough to ship to the browser and strong enough to reach 2048 reliably and 4096 often.
DEFAULT_SHAPES = [
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)],   # 5-tuple
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],   # 5-tuple
    [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)],   # 5-tuple
    [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)],   # 5-tuple
    [(0, 0), (0, 1), (0, 2), (0, 3)],           # 4-tuple (full row)
    [(0, 0), (0, 1), (1, 0), (1, 1)],           # 4-tuple (2x2 square)
]


def _rot90(cell):
    r, c = cell
    return (c, N - 1 - r)


def _reflect(cell):
    r, c = cell
    return (r, N - 1 - c)


def _symmetries(shape):
    """Return the shape's deduplicated symmetric variants; each is a tuple of flat
    indices (r*N+c) in the original cell order."""
    variants = []
    seen = set()
    cur = list(shape)
    for _ in range(4):                       # 0/90/180/270 degrees
        for cells in (cur, [_reflect(x) for x in cur]):
            flat = tuple(r * N + c for (r, c) in cells)
            if flat not in seen:
                seen.add(flat)
                variants.append(flat)
        cur = [_rot90(x) for x in cur]
    return variants


class NTupleNetwork:
    def __init__(self, shapes=None, symbols=16):
        self.shapes = shapes if shapes is not None else DEFAULT_SHAPES
        self.symbols = symbols
        self.lengths = [len(s) for s in self.shapes]
        # Symmetric variants (flat indices) per shape
        self.variants = [_symmetries(s) for s in self.shapes]
        # Place values [1, sym, sym^2, ...] per shape
        self.powers = [[symbols ** k for k in range(len(s))] for s in self.shapes]
        # One weight table per shape
        self.tables = [np.zeros(symbols ** len(s), dtype=np.float64) for s in self.shapes]
        # For normalization: total number of lookups
        self.num_lookups = sum(len(v) for v in self.variants)
        # For vectorization: variant index matrices (V_si, len_si) and place-value vectors
        self._var_idx = [np.array(v, dtype=np.int64) for v in self.variants]
        self._pw = [np.array(p, dtype=np.int64) for p in self.powers]

    # ---- value & update ----
    def value(self, board):
        flat = board.reshape(-1).astype(np.int64)
        total = 0.0
        for si in range(len(self.shapes)):
            # Table index per variant: encode that variant's cell exponents in base `symbols`
            idx = (flat[self._var_idx[si]] * self._pw[si]).sum(axis=1)
            total += self.tables[si][idx].sum()
        return float(total)

    def update(self, board, delta):
        """Apply `delta` (already scaled by the learning rate) to V(board), split evenly
        across contributing entries. Return the updated V."""
        flat = board.reshape(-1).astype(np.int64)
        per = delta / self.num_lookups
        new_total = 0.0
        for si in range(len(self.shapes)):
            idx = (flat[self._var_idx[si]] * self._pw[si]).sum(axis=1)
            np.add.at(self.tables[si], idx, per)   # handles duplicate indices within a table
            new_total += self.tables[si][idx].sum()
        return float(new_total)

    # ---- persistence ----
    def save(self, path):
        np.savez_compressed(
            path,
            symbols=np.int64(self.symbols),
            shapes=np.array(_shapes_to_array(self.shapes), dtype=object),
            **{f"t{i}": self.tables[i] for i in range(len(self.tables))},
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        symbols = int(data["symbols"])
        shapes = _array_to_shapes(data["shapes"])
        net = cls(shapes=shapes, symbols=symbols)
        for i in range(len(net.tables)):
            net.tables[i] = data[f"t{i}"].astype(np.float64)
        return net

    def param_count(self):
        return int(sum(t.size for t in self.tables))


def _shapes_to_array(shapes):
    return [np.array(s, dtype=np.int64) for s in shapes]


def _array_to_shapes(arr):
    return [[tuple(int(x) for x in cell) for cell in shape] for shape in arr]
