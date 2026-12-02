"""stq_spec1.py -- reference decode of sushi's STQ trellis banks with the SPEC1 codebook, in numpy.

The STQ-1.75bpw pack stores its TRUNK this way (`trunk_quant`: spec1, window 15, table `spec1-w15`, digest
37f72431): the attention projections wq_a/wq_b/wkv/wo_a/wo_b and the shared expert w1/w2/w3 at n=64 (K4), and
the head at n=96 (K6). The routed experts are PAIR1 (tools/stq_pair1.py); everything that is not the codebook
is shared with that module: the tile bitstream, the fragment order, the 16x16 tiles and the rotated basis
`y = svh * H(W^T H(x * suh))`.

What SPEC1 changes, from sushi (MIT) `src/exl3/expert_exl3.zig` (`unpackTile`, `decodeHashMask`) and
`src/exl3/codebook_tables.zig` (the `spec1-w15` rows):

* Every weight has its OWN codeword: weight t's is the window ending at `bitEnd(t)`, both the even and the odd
  ones (PAIR1 reads only the odd). `unpackTile` cuts the pair (2j, 2j+1) from one 32-bit funnel whose high word
  is the one holding the EVEN window's first bit.
* The window is 15 bits: the codeword is masked to its low 15 bits (`window` = 15 in the pack's config).
* One row `(mult, mask)` per rate n = 16, 18 ... 128: `p = cw * mult`, the weight is the fp16 sum of the two
  halves of `p & mask`, times 4096.
* Trunk banks are in PACK order, `[in/16, out/16, n]` (tile (tk, tn) at `tk * OT + tn`); the grouped `wo_a` is
  `[groups, in/16, out/16, n]`. Only the routed experts are stored pair_major.

`TABLE_DIGESTS` re-derives sushi's pinned table digests from the rows here, so a transcription error in either
table fails a test instead of decoding quietly wrong weights.
"""

from __future__ import annotations

import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_pair1 as P  # noqa: E402

WINDOW = 15
WINDOW_MASK = (1 << WINDOW) - 1

# sushi `w15Pairs()` / sashimi `spec1-w15`: (mult, mask) for n = 16, 18 ... 128.
_W15 = [
    (0x84d1cf89, 0x8fe08947), (0x84c1cf49, 0x8fe48a47), (0x84d1cfe9, 0x8fe08a47), (0x84d1cfc9, 0x8ff08b67),
    (0x84c1cf49, 0x8fe08b47), (0x84c1cf99, 0x8fa08b66), (0x862c1d37, 0x8ff28c50), (0x84641fb7, 0x8fa08c40),
    (0x846c1fa7, 0x8fe08c80), (0x844c1fd7, 0x8ffe8c98), (0x846c1fa7, 0x8ffe8d10), (0x845c1f77, 0x8ffa8e10),
    (0x843c1fa7, 0x8ffe8e40), (0x843c1fa7, 0x8ffe8e40), (0x842c1fc7, 0x8fff8f00), (0x843c1fb7, 0x8ffe8f10),
    (0x84181fb5, 0x8fe08f80), (0x84081f75, 0x8ffa8f72), (0x84081f75, 0x8fd68fd0), (0x84241f27, 0x8ffc8fc0),
    (0x84081f73, 0x8fe08f80), (0x84081f75, 0x8fbe8ff0), (0x3fed4cef, 0x8fe08fe0), (0x3fed4cef, 0x8fc18ff2),
    (0x3fed4cef, 0x8ff08ff0), (0x3fed4cef, 0x8fe28ff0), (0x3fed4cef, 0x8fe08fe0), (0x80081b7b, 0x8ff08fc8),
    (0x80081b7b, 0x8ff48fc0), (0x400036cb, 0x8f448fff), (0x400036cb, 0x8fe48fff), (0x400036cb, 0x8f448ff9),
    (0x8000387b, 0x8fe08ff7), (0x8000387b, 0x8fc08fee), (0x80003779, 0x8fe88ffe), (0x80003779, 0x8fc88ffc),
    (0x80003779, 0x8fca8ffc), (0x80003779, 0x8fcc8ffe), (0x80003879, 0x8ffc8fef), (0x50003851, 0x8ff98fff),
    (0xd0003751, 0x8ff98fff), (0x50003851, 0x8ff98ff6), (0xd0003931, 0x8ff98fff), (0xd0003931, 0x8ff98ffa),
    (0xd0003931, 0x8ff48ffa), (0x300031b1, 0x8ffb8ffc), (0x300031b1, 0x8ffa8ffe), (0x300031b1, 0x8ffb8ffc),
    (0xc00031f1, 0x8ffe8ffa), (0x400031f1, 0x8ffe8ffe), (0x400031f1, 0x8ffe8ffe), (0x40003931, 0x8ffc8ffc),
    (0x40003931, 0x8ffc8ffc), (0x40003931, 0x8ff88ffe), (0x40003931, 0x8ff88ffc), (0x80003811, 0x8ffc8ffc),
    (0x80003811, 0x8ffc8ffc),
]
SPEC1_W15: dict[int, tuple[int, int]] = {16 + 2 * i: r for i, r in enumerate(_W15)}
RATES = tuple(sorted(SPEC1_W15))

# sushi codebook_tables.zig pins these; `table_digest` recomputes them.
TABLE_DIGESTS = {"spec1-w15": "37f72431", "pair1-w16-v1": "c089b4eb"}


def table_digest(name: str) -> str:
    """sushi `digestOf`: first 8 hex of sha256 over `<n>,<field as 8 lowercase hex>...\\n`, ascending n."""
    if name == "spec1-w15":
        rows = [(n, SPEC1_W15[n]) for n in RATES]
    elif name == "pair1-w16-v1":
        rows = [(n, P.PAIR1_ROWS[n]) for n in P.RATES]
    else:
        raise KeyError(name)
    text = "".join(f"{n}" + "".join(f",{v:08x}" for v in r) + "\n" for n, r in rows)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def check_rate(n: int) -> None:
    if n not in SPEC1_W15:
        raise ValueError(f"spec1-w15 has no row for n={n} (K={n / 16}); admitted: even n in 16..128")


def taps(n: int):
    """Per pair j (0..127), sushi `unpackTile`: the high word (holding the even window's first bit), the low word
    (holding the odd window's last bit), the right shift of that 64-bit pair, and the even window's offset
    (`fresh` = bitEnd(2j+1) - bitEnd(2j)). Odd codeword = funnel & 0xFFFF, even = (funnel >> fresh) & 0xFFFF."""
    check_rate(n)
    total, wc = 16 * n, n // 2
    j = np.arange(128)
    e0 = ((2 * j + 1) * n) >> 4
    e1 = ((2 * j + 2) * n) >> 4
    bit0 = e0 + total - 16
    bit2 = e1 + total
    hi = (bit0 // 32) % wc
    lo_u = (bit2 - 1) // 32
    return hi, lo_u % wc, (lo_u + 1) * 32 - bit2, e1 - e0


def unpack(halfwords: np.ndarray, n: int) -> np.ndarray:
    """All 256 codewords of each tile, unmasked: u16 [..., n] -> u16 [..., 256] (sushi `unpackTile`)."""
    hi, lo, shift, fresh = taps(n)
    w = P.tile_words(halfwords).astype(np.uint64)
    funnel = ((w[..., hi] << np.uint64(32)) | w[..., lo]) >> shift.astype(np.uint64)
    out = np.empty(halfwords.shape[:-1] + (256,), dtype=np.uint16)
    out[..., 0::2] = ((funnel >> fresh.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint16)
    out[..., 1::2] = (funnel & np.uint64(0xFFFF)).astype(np.uint16)
    return out


def decode_codewords(cw: np.ndarray, n: int) -> np.ndarray:
    """SPEC1 weight of each (window-masked) codeword, fp16 (sushi `decodeHashMask`)."""
    mult, mask = SPEC1_W15[n]
    p = (cw.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    return P._half_sum_scaled((p & np.uint64(mask)).astype(np.uint32))


def decode_all_codewords(n: int) -> np.ndarray:
    """fp16 bits of every 15-bit codeword at rate n (the GPU check's truth): u16 [32768]."""
    return decode_codewords(np.arange(1 << WINDOW, dtype=np.uint32), n).view(np.uint16)


def decode_tiles(halfwords: np.ndarray, n: int) -> np.ndarray:
    """u16 [..., n] -> fp16 [..., 16, 16] row-major (row = input index, column = output index)."""
    cw = unpack(halfwords, n) & np.uint16(WINDOW_MASK)
    vals = np.empty(cw.shape, dtype=np.float16)
    vals[..., P.TC_PERM] = decode_codewords(cw, n)
    return vals.reshape(halfwords.shape[:-1] + (16, 16))


def dense_inner(trellis: np.ndarray, n: int) -> np.ndarray:
    """Pack-order bank [IT, OT, n] -> inner weights fp32 [in, out]."""
    it, ot, _ = trellis.shape
    tiles = decode_tiles(trellis, n).astype(np.float32)
    return tiles.transpose(0, 2, 1, 3).reshape(it * 16, ot * 16)


def dense_full(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int) -> np.ndarray:
    """The bank as an ordinary [in, out] matrix, y = x @ W, float64 (sushi `reconstructPublic`, unrounded)."""
    w = dense_inner(trellis, n).astype(np.float64)
    w = P.hadamard_blocks(w.T).T
    w = w * suh.astype(np.float64)[:, None]
    w = P.hadamard_blocks(w)
    return w * svh.astype(np.float64)[None, :]


def project_f64(x: np.ndarray, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int) -> np.ndarray:
    """svh * H(H(x * suh) @ W_inner) in float64, no intermediate rounding: the kernel's oracle."""
    d = x.astype(np.float64) * suh.astype(np.float64)
    inner = P.hadamard_blocks(d) @ dense_inner(trellis, n).astype(np.float64)
    return P.hadamard_blocks(inner) * svh.astype(np.float64)


# ------------------------------------------------------------------- the release's FP8, for cross-checks
def _e4m3_table() -> np.ndarray:
    """float32 value of every float8_e4m3fn byte (no infinities; 0x7F/0xFF are NaN)."""
    b = np.arange(256)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 0x7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    v = s * v
    v[(b & 0x7F) == 0x7F] = np.nan
    return v.astype(np.float32)


E4M3 = _e4m3_table()


def dequant_fp8_block(weight_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Release FP8 linear [out, in] with UE8M0 block scales [out/b, in/b] -> float32 [out, in]."""
    out, inn = weight_u8.shape
    bo, bi = out // scale_u8.shape[0], inn // scale_u8.shape[1]
    s = np.ldexp(np.float32(1.0), scale_u8.astype(np.int32) - 127).astype(np.float32)
    s = np.repeat(np.repeat(s, bo, axis=0), bi, axis=1)
    return E4M3[weight_u8] * s
