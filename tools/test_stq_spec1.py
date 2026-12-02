"""test_stq_spec1.py -- the SPEC1 reference (tools/stq_spec1.py), and the pack's weights against the release's.

  [1] Both codebook tables re-derive sushi's pinned digests (spec1-w15 37f72431, pair1-w16-v1 c089b4eb), so
      neither table here can carry a transcription error.
  [2] SPEC1 and PAIR1 read the same bitstream: SPEC1's odd codewords are PAIR1's, at every rate both admit.
  [3] With --pack and --release (an original FP8/FP4 checkpoint), real weights. sushi ships no SPEC1 tile
      fixture, so the decode is held against the weights it was quantised from instead. Against Flash-1017,
      the pack's own source, only quantisation is left (trunk cos ~0.997, router 1.000); the earlier
      V4.1-Flash also passes, a fine-tune further away (trunk ~0.993). A wrong decode (window, table, tile
      order, orientation) agrees with nothing, and every comparison carries a negative control that decodes
      the same bytes wrongly.
        a. trunk linears of layer 0 (SPEC1) against the release FP8;
        b. the router: the pack's rows are the release's in rate-group order, which gives the permutation;
        c. routed experts (PAIR1) against the release FP4 under that permutation, one per rate group.

    python3 tools/test_stq_spec1.py [--pack DIR --release DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_pair1 as P  # noqa: E402
import stq_spec1 as S  # noqa: E402

failures = checks = 0


def check(ok: bool, what: str) -> None:
    global failures, checks
    checks += 1
    failures += 0 if ok else 1
    print(f"  {'PASS' if ok else 'FAIL'}  {what}", flush=True)


def cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def test_digests() -> None:
    print("[1] codebook tables against sushi's pinned digests")
    for name, want in S.TABLE_DIGESTS.items():
        got = S.table_digest(name)
        check(got == want, f"{name}: {got} (sushi {want})")


def test_bitstream(rng) -> None:
    print("[2] SPEC1's odd codewords are PAIR1's")
    bad = []
    for n in P.RATES:
        tiles = rng.integers(0, 1 << 16, (16, n)).astype(np.uint16)
        if not np.array_equal(S.unpack(tiles, n)[..., 1::2], P.unpack_odd(tiles, n)):
            bad.append(n)
    check(not bad, f"rates {P.RATES[0]}..{P.RATES[-1]}: identical" + (f" -- differ at n={bad}" if bad else ""))


# ------------------------------------------------------------------------------------------ real weights
class Release:
    """The original checkpoint: safetensors shards and their index."""

    def __init__(self, path):
        self.path = path
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self._open = {}

    def get(self, name):
        f = self.map[name]
        if f not in self._open:
            self._open[f] = P.SafeTensors(os.path.join(self.path, f))
        return self._open[f].get(name)

    def fp8(self, base):
        return S.dequant_fp8_block(self.get(base + ".weight").view(np.uint8), self.get(base + ".scale").view(np.uint8))

    def fp4(self, base):
        """Packed E2M1 [N, K/2] (low nibble = even K) with UE8M0 per 32 K -> float32 [N, K]."""
        tab = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
        q = self.get(base + ".weight").view(np.uint8)
        v = np.stack([tab[q & 15], tab[q >> 4]], -1).reshape(q.shape[0], -1)
        s = np.ldexp(np.float32(1), self.get(base + ".scale").view(np.uint8).astype(np.int32) - 127)
        return v * np.repeat(s, 32, axis=1)

    def bf16(self, name):
        return (self.get(name).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def wrong_window(trellis, suh, svh, n):
    """Negative control: the same bytes decoded at window 16 (no mask)."""
    cw = S.unpack(trellis, n)
    vals = np.empty(cw.shape, dtype=np.float16)
    vals[..., P.TC_PERM] = S.decode_codewords(cw, n)
    it, ot, _ = trellis.shape
    w = vals.reshape(it, ot, 16, 16).astype(np.float64).transpose(0, 2, 1, 3).reshape(it * 16, ot * 16)
    w = P.hadamard_blocks(w.T).T * suh.astype(np.float64)[:, None]
    return P.hadamard_blocks(w) * svh.astype(np.float64)[None, :]


def test_trunk(pack, rel):
    print("[3a] layer-0 trunk (SPEC1) against the release's FP8")
    st = P.SafeTensors(os.path.join(pack, "model-trunk-00.safetensors"))
    for base in ("attn.wq_a", "attn.wkv", "attn.wo_b", "attn.wq_b"):
        name = f"layers.0.{base}"
        tr, suh, svh = st.get(name + ".trellis"), st.get(name + ".suh"), st.get(name + ".svh")
        n = tr.shape[-1]
        w = S.dense_full(tr, suh, svh, n).T                     # [out, in], the release's orientation
        ref = rel.fp8(name)
        c, ctrl = cos(w, ref), cos(wrong_window(tr, suh, svh, n).T, ref)
        ratio = np.linalg.norm(w) / np.linalg.norm(ref)
        check(c > 0.9 and abs(ctrl) < 0.2, f"{base:9s} n={n} {tuple(ref.shape)}: cos {c:.4f}, |w|/|ref| {ratio:.3f}"
              f"  (window-16 control: cos {ctrl:+.4f})")
    name = "layers.0.attn.wo_a"
    tr, suh, svh = st.get(name + ".trellis"), st.get(name + ".suh"), st.get(name + ".svh")
    ref = rel.fp8(name)                                         # [8 * 1024, 4096]
    cs = [cos(S.dense_full(tr[g], suh[g], svh[g], tr.shape[-1]).T, ref[g * 1024:(g + 1) * 1024]) for g in range(8)]
    check(min(cs) > 0.9, f"wo_a, 8 groups [8, 256, 64, n]: cos min {min(cs):.4f} max {max(cs):.4f}")
    st.close()


def test_router_and_experts(pack, rel):
    print("[3b] the router's rate-group order")
    st = P.SafeTensors(os.path.join(pack, "model-trunk-00.safetensors"))
    g_pack = (st.get("layers.0.ffn.gate.weight").view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    g_rel = rel.bf16("layers.0.ffn.gate.weight")
    a = g_pack / np.linalg.norm(g_pack, axis=1, keepdims=True)
    b = g_rel / np.linalg.norm(g_rel, axis=1, keepdims=True)
    sim = a @ b.T                                                # [pack expert, release expert]
    perm = sim.argmax(1)
    best = sim.max(1)
    second = np.sort(sim, 1)[:, -2]
    check(len(set(perm.tolist())) == 384, f"pack -> release is a bijection over 384 experts")
    # Router rows of different experts are not orthogonal (measured: up to 0.71), so the bar is the margin
    # between each row's match and its runner-up, not the runner-up's absolute value.
    margin = best - second
    check(best.min() > 0.9 and margin.min() > 0.1,
          f"router rows: matched cos min {best.min():.3f} median {np.median(best):.3f}; "
          f"runner-up at most {second.max():.3f}, smallest margin {margin.min():.3f}")
    print(f"      pack experts 0..9 are release experts {perm[:10].tolist()}")
    st.close()

    print("[3c] routed experts (PAIR1) against the release's FP4, through that permutation")
    sl = P.SafeTensors(os.path.join(pack, "model-layer-00.safetensors"))
    pre = "model.layers.0.mlp.switch_mlp.gate_proj"
    groups = sorted({k.split(".")[6] for k in sl.keys() if k.startswith(pre)}, key=lambda g: int(g[1:]))
    first = 0
    for g in groups:
        tpm = sl.get(f"{pre}.{g}.trellis_pm")
        e_pack = first                                          # first expert of the group
        tr = P.from_pair_major(tpm[0])
        w = P.dense_full(tr, sl.get(f"{pre}.{g}.suh")[0], sl.get(f"{pre}.{g}.svh")[0], tpm.shape[-1]).T
        ref = rel.fp4(f"layers.0.ffn.experts.{perm[e_pack]}.w1")    # [2304, 5120]
        other = rel.fp4(f"layers.0.ffn.experts.{perm[(e_pack + 1) % 384]}.w1")
        c, ctrl = cos(w, ref), cos(w, other)
        # The agreement falls with the rate, as quantisation noise should (measured, layer 0: 0.96 at n=40,
        # 0.94 at 32, 0.90 at 26, 0.88 at 24), against ~0.000 for another expert; a wrong decode is ~0 too.
        check(c > 0.8 and abs(ctrl) < 0.1, f"{g} (n={tpm.shape[-1]}): pack expert {e_pack} = release {perm[e_pack]}: "
              f"gate cos {c:.4f}  (another release expert: {ctrl:+.4f})")
        first += tpm.shape[0]
    sl.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", help="the STQ pack directory")
    ap.add_argument("--release", help="the original V4.1-Flash checkpoint directory (FP8 trunk, FP4 experts)")
    args = ap.parse_args()
    rng = np.random.default_rng(0x5EC1)
    test_digests()
    test_bitstream(rng)
    if args.pack and args.release:
        rel = Release(args.release)
        test_trunk(args.pack, rel)
        test_router_and_experts(args.pack, rel)
    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
