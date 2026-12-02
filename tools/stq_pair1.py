"""stq_pair1.py -- reference decode of sushi's STQ trellis banks with the PAIR1 codebook, in numpy.

This is the format of `beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` (pack revision 2.0): the
routed experts are EXL3-style trellis banks (QTIP family) that sushi decodes on Apple Silicon. Nothing
here is Metal-specific, so the same bytes can feed a V100 kernel; this module is the specification that
kernel is held to, the way `fp4_decode.py` is for the FP4 path.

Ported from sushi (MIT, github.com/beamivalice/sushi), `src/exl3/expert_exl3.zig`: `unpackTile`,
`decodePair`, `tensorCorePerm`, `hadamard128`, `prepareInput`/`innerGemv`/`finishOutput`, and the
`PAIR1_ROWS` table (equal to sashimi's `PAIR1_CONSTANTS`). `tools/test_stq_pair1.py` holds it against
sushi's own fixture, which sashimi's independent numpy decoder wrote.

The format, as this module reads it:

* A bank is 16x16 tiles of 256 weights. A tile at rate n (K = n/16 bits per weight) is n u16 halfwords,
  read as n/2 little-endian u32 words; the bitstream runs MSB-first through those words.
* Weight t's 16-bit codeword is the window that ENDS at bit `((t+1)*n) >> 4`, tail-biting: the stream is
  read one lap up (`+ 16*n`) and the word index wraps modulo n/2, so the first windows take their high
  bits from the end of the tile.
* PAIR1 decodes weights 2j and 2j+1 from ONE codeword, the window of weight 2j+1. With the rate's row
  `(mult, rot, mask0, mask1)`: `p = cw * mult`; weight 2j is the half sum of `p & mask0` and weight 2j+1
  that of `rotl(p, rot) & mask1`. "Half sum" = the two fp16 halves of the masked word added and rounded
  to fp16, then times 4096 (exact). The halves are tiny and often subnormal, so the add must keep
  subnormals (it does, in fp16 hardware and in numpy).
* Decode order is the tensor-core fragment order, not row-major: value i of the tile lands at
  `TC_PERM[i]` of the row-major 16x16 tile, whose row is the INPUT index and column the OUTPUT index.
* A bank `[in, out]` is `trellis [IT, OT, n]` in pack order (tile (tk, tn) at `tk * OT + tn`), or
  `trellis_pm [OT/2, IT, 2, n]` in the `pair_major` order the DeepSeek pack ships: an output tile
  pair's whole K range is one contiguous run.
* The weights live in a rotated basis. `y = svh * H(W^T H(x * suh))` with H the 128-point
  Walsh-Hadamard (natural order, scaled 1/sqrt(128)) applied per 128-block, `suh` [in] and `svh` [out]
  fp16. sushi rounds the rotated input and the inner sum to fp16; `project` does the same so the two
  agree, and `project_f64` is the unrounded oracle.
"""

from __future__ import annotations

import json
import mmap
import struct

import numpy as np

TILE = 16
TILE_VALUES = TILE * TILE
HAD = 128
HAD_SCALE = 0.08838834764831845  # 1/sqrt(128), sushi's HAD_SCALE
PAIR_SCALE = 4096.0

# (mult, rot, mask0, mask1) per even rate n = 24..64; sushi `PAIR1_ROWS`, sashimi `PAIR1_CONSTANTS`.
PAIR1_ROWS: dict[int, tuple[int, int, int, int]] = {
    24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    28: (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    30: (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),
    32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    34: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    36: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    38: (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),
    40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    42: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    44: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    46: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    50: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    52: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    54: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    60: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    62: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
}
RATES = tuple(sorted(PAIR1_ROWS))


def _tc_perm() -> np.ndarray:
    """sushi `tensorCorePerm`: decode-order value i -> row-major position in the 16x16 tile."""
    out = np.empty(TILE_VALUES, dtype=np.int64)
    for thread in range(32):
        row0 = (thread % 4) * 2
        rows = (row0, row0 + 1, row0 + 8, row0 + 9)
        col0 = thread // 4
        for j, (r, c) in enumerate([(r, col0) for r in rows] + [(r, col0 + 8) for r in rows]):
            out[thread * 8 + j] = r * TILE + c
    return out


TC_PERM = _tc_perm()


def check_rate(n: int) -> None:
    if n not in PAIR1_ROWS:
        raise ValueError(f"PAIR1 has no row for n={n} (K={n / 16}); admitted: even n in 24..64")


def odd_taps(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per pair j (0..127): the two tile words holding weight 2j+1's window, and the right shift.

    The window is the 16 bits ending at `bitEnd(2j+1)`, read one lap up. `hi` is the word its first bit
    falls in and `lo` the word of its last bit (equal when it does not straddle); the codeword is
    `((w[hi] << 32 | w[lo]) >> shift) & 0xFFFF`. Same words and shift as sushi's `unpackTile` funnel.
    """
    check_rate(n)
    total, wc = TILE * n, n // 2
    j = np.arange(TILE_VALUES // 2)
    e1 = ((2 * j + 2) * n) >> 4          # bitEnd(2j+1)
    bit2 = e1 + total                    # one past the window's last bit, one lap up
    lo_u = (bit2 - 1) // 32
    hi = ((bit2 - 16) // 32) % wc
    lo = lo_u % wc
    shift = (lo_u + 1) * 32 - bit2
    return hi, lo, shift


def tile_words(halfwords: np.ndarray) -> np.ndarray:
    """u16 [..., n] -> u32 [..., n/2], halfword 2i low and 2i+1 high (sushi `wordU32`)."""
    h = halfwords.astype(np.uint32)
    return h[..., 0::2] | (h[..., 1::2] << 16)


def unpack_odd(halfwords: np.ndarray, n: int) -> np.ndarray:
    """The 128 odd codewords of each tile: u16 [..., n] -> u16 [..., 128]."""
    hi, lo, shift = odd_taps(n)
    w = tile_words(halfwords).astype(np.uint64)
    merged = (w[..., hi] << np.uint64(32)) | w[..., lo]
    return ((merged >> shift.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint16)


def _half_sum_scaled(halves: np.ndarray) -> np.ndarray:
    """fp16(fp16(lo) + fp16(hi)) * 4096 -> fp16, from a u32 holding the two halves (sushi `halfSumScaled`)."""
    lo = (halves & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (halves >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
    s = (lo + hi).astype(np.float16)
    return (s.astype(np.float32) * np.float32(PAIR_SCALE)).astype(np.float16)


def decode_pairs(cw: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Both weights of each pair from its odd codeword: (w_even, w_odd), fp16."""
    mult, rot, mask0, mask1 = PAIR1_ROWS[n]
    p = (cw.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    r = ((p << np.uint64(rot)) | (p >> np.uint64(32 - rot))) & np.uint64(0xFFFFFFFF)
    a = (p & np.uint64(mask0)).astype(np.uint32)
    b = (r & np.uint64(mask1)).astype(np.uint32)
    return _half_sum_scaled(a), _half_sum_scaled(b)


def decode_all_codewords(n: int) -> np.ndarray:
    """u32 [65536]: pair weight 2j's fp16 bits low, 2j+1's high, for every codeword (the GPU check's truth)."""
    w0, w1 = decode_pairs(np.arange(1 << 16, dtype=np.uint32), n)
    return w0.view(np.uint16).astype(np.uint32) | (w1.view(np.uint16).astype(np.uint32) << 16)


def decode_tiles(halfwords: np.ndarray, n: int) -> np.ndarray:
    """u16 [..., n] -> fp16 [..., 16, 16] row-major (row = input index, column = output index)."""
    cw = unpack_odd(halfwords, n)
    w0, w1 = decode_pairs(cw, n)
    vals = np.empty(halfwords.shape[:-1] + (TILE_VALUES,), dtype=np.float16)
    vals[..., TC_PERM[0::2]] = w0
    vals[..., TC_PERM[1::2]] = w1
    return vals.reshape(halfwords.shape[:-1] + (TILE, TILE))


# ------------------------------------------------------------------------------------------ layouts
def from_pair_major(tpm: np.ndarray) -> np.ndarray:
    """`trellis_pm` [..., OT/2, IT, 2, n] -> pack order [..., IT, OT, n] (sushi `layout.tileMajor` inverse)."""
    *lead, q, it, two, n = tpm.shape
    assert two == 2
    t = np.moveaxis(tpm, -4, -3)                      # [..., IT, OT/2, 2, n]
    return t.reshape(*lead, it, 2 * q, n)


def to_pair_major(t: np.ndarray) -> np.ndarray:
    *lead, it, ot, n = t.shape
    assert ot % 2 == 0
    return np.moveaxis(t.reshape(*lead, it, ot // 2, 2, n), -4, -3).copy()


def dense_inner(trellis: np.ndarray, n: int) -> np.ndarray:
    """Pack-order bank [IT, OT, n] -> the inner weights fp32 [in, out] (sushi `reconstructInner`)."""
    it, ot, _ = trellis.shape
    tiles = decode_tiles(trellis, n).astype(np.float32)          # [IT, OT, 16, 16]
    return tiles.transpose(0, 2, 1, 3).reshape(it * TILE, ot * TILE)


# ----------------------------------------------------------------------------------------- hadamard
def hadamard_matrix() -> np.ndarray:
    """H128, natural (Sylvester) order, scaled: H[r, k] = (-1)^popcount(r & k) / sqrt(128). Symmetric."""
    r = np.arange(HAD)
    bits = np.bitwise_and.outer(r, r)
    par = np.zeros_like(bits)
    for b in range(7):
        par ^= (bits >> b) & 1
    return np.where(par == 0, 1.0, -1.0) * HAD_SCALE


_H = hadamard_matrix()


def hadamard_blocks(v: np.ndarray) -> np.ndarray:
    """H128 down the last axis, one 128-block at a time, in float64."""
    assert v.shape[-1] % HAD == 0
    b = v.astype(np.float64).reshape(*v.shape[:-1], -1, HAD)
    return (b @ _H).reshape(v.shape)


# -------------------------------------------------------------------------------------- projection
def _f16(v):
    return np.asarray(v, dtype=np.float32).astype(np.float16).astype(np.float32)


def prepare_input(x: np.ndarray, suh: np.ndarray) -> np.ndarray:
    """sushi `prepareInput`: fp16(H(fp16(x) * suh)), fp32 out."""
    d = _f16(x) * suh.astype(np.float32)
    return _f16(hadamard_blocks(d))


def finish_output(inner: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """sushi `finishOutput`: fp16(H(inner) * svh)."""
    return _f16(hadamard_blocks(inner) * svh.astype(np.float64))


def project(x: np.ndarray, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int) -> np.ndarray:
    """One bank on rows `x` [..., in], with sushi's fp16 roundings (`project`): what a kernel must match."""
    xt = prepare_input(x, suh)
    inner = _f16(xt.astype(np.float64) @ dense_inner(trellis, n).astype(np.float64))
    return finish_output(inner, svh)


def project_f64(x: np.ndarray, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int) -> np.ndarray:
    """The same bank with no intermediate rounding: the oracle a kernel's error is scored against."""
    d = x.astype(np.float64) * suh.astype(np.float64)
    inner = hadamard_blocks(d) @ dense_inner(trellis, n).astype(np.float64)
    return hadamard_blocks(inner) * svh.astype(np.float64)


def dense_full(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int) -> np.ndarray:
    """The bank as an ordinary [in, out] matrix, y = x @ W, float64 (sushi `reconstructPublic`, unrounded)."""
    w = dense_inner(trellis, n).astype(np.float64)
    w = hadamard_blocks(w.T).T                       # H down the input axis
    w = w * suh.astype(np.float64)[:, None]
    w = hadamard_blocks(w)                           # H along the output axis
    return w * svh.astype(np.float64)[None, :]


def expert_f64(x: np.ndarray, gate, up, down, limit: float = 10.0) -> np.ndarray:
    """A clamped SwiGLU routed expert in float64; each bank is (trellis_pack_order, suh, svh, n).

    The clamp is DeepSeek-V4.1's pre-SiLU one, `silu(min(g, L)) * clamp(u, -L, L)`, the same as
    `fp4_moe_sm70_cuda.cu`'s `moe_up`.
    """
    g = project_f64(x, *gate)
    u = project_f64(x, *up)
    if limit > 0:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    act = g / (1.0 + np.exp(-g)) * u
    return project_f64(act, *down)


# ------------------------------------------------------------------------------------- safetensors
_DT = {"U16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8, "I8": np.int8, "I32": np.int32,
       "BF16": np.uint16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "I64": np.int64}


class SafeTensors:
    """Minimal read-only, mmap-backed safetensors reader (no torch, no safetensors package)."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(n))
        self.meta = self.header.pop("__metadata__", {})
        self._base = 8 + n
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return [k for k in self.header if not k.startswith("__pad__.")]

    def get(self, name: str) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        arr = np.frombuffer(self._mm, dtype=_DT[h["dtype"]], count=(b - a) // np.dtype(_DT[h["dtype"]]).itemsize,
                            offset=self._base + a)
        return arr.reshape(h["shape"])

    def close(self):
        # Arrays returned by `get` are views on the map; while any is alive the map cannot close
        # (BufferError) and is left to the garbage collector instead.
        try:
            self._mm.close()
        except BufferError:
            pass
        self._f.close()
