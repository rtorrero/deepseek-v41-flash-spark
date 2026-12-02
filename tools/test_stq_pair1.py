"""test_stq_pair1.py -- the PAIR1 reference decode (tools/stq_pair1.py), on the CPU.

1. Bit-exact against sushi's fixture `tools/fixtures/exl3_pair1_tiles.safetensors`: random packed tiles at
   every even rate n = 24..64, decoded row-major by sashimi's independent numpy decoder. This is the check
   that the bit order, the tail-biting, the pair codec and the fragment permutation are all right.
2. The two layouts agree (pack order <-> pair_major round trip).
3. The Hadamard is orthonormal and symmetric.
4. `project_f64` equals the bank as a dense matrix (`dense_full`), so the rotated-basis contract is read
   the right way round (suh on the input side, svh on the output side).
5. `project` (sushi's fp16 roundings) stays within fp16 noise of the oracle.
6. Optional, `--pack <dir>`: one real expert of the downloaded pack decodes to finite weights of a sane
   scale, and its output under a random input has the size of a real expert's.

    python3 tools/test_stq_pair1.py [--pack /mnt/12tb/dsv41-loop/stq-1.75bpw]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stq_pair1 as S  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "exl3_pair1_tiles.safetensors")
failures = 0
checks = 0


def check(ok: bool, what: str) -> None:
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {what}")


def test_fixture() -> None:
    print("[1] sushi/sashimi fixture, every even rate 24..64")
    st = S.SafeTensors(FIXTURE)
    print(f"      fixture written by sashimi {st.meta.get('sashimi', '?')[:12]}")
    for n in S.RATES:
        packed = st.get(f"trellis_n{n}")
        want = st.get(f"decoded_n{n}")                       # [tiles, 256] fp16 bits, row-major
        got = S.decode_tiles(packed, n).reshape(packed.shape[0], 256).view(np.uint16)
        bad = np.flatnonzero(got != want)
        check(bad.size == 0, f"n={n:2d} (K{n / 16:g}): {packed.shape[0]} tiles bit-exact"
              + ("" if bad.size == 0 else f" -- first mismatch at flat {bad[0]}"))
    st.close()


def test_layouts(rng) -> None:
    print("[2] pack order <-> pair_major")
    t = rng.integers(0, 1 << 16, (3, 8, 10, 24)).astype(np.uint16)   # [E, IT, OT, n]
    pm = S.to_pair_major(t)
    check(pm.shape == (3, 5, 8, 2, 24), f"pair_major shape {pm.shape}")
    check(np.array_equal(S.from_pair_major(pm), t), "round trip is the identity")
    # tile (tk, tn) of expert e sits at pm[e, tn // 2, tk, tn % 2]
    check(np.array_equal(pm[1, 3, 5, 1], t[1, 5, 7]), "tile (5, 7) lands at [3, 5, 1]")


def test_hadamard() -> None:
    print("[3] H128")
    H = S.hadamard_matrix()
    check(np.allclose(H @ H, np.eye(128), atol=1e-12), "orthonormal (H @ H = I)")
    check(np.array_equal(H, H.T), "symmetric")


def test_projection(rng) -> None:
    print("[4,5] the rotated-basis projection")
    n, IT, OT = 28, 16, 8                                   # in 256, out 128
    tr = rng.integers(0, 1 << 16, (IT, OT, n)).astype(np.uint16)
    suh = (rng.standard_normal(IT * 16) * 0.05 + 0.1).astype(np.float16)
    svh = (rng.standard_normal(OT * 16) * 0.05 + 0.1).astype(np.float16)
    x = rng.standard_normal((3, IT * 16)).astype(np.float32)
    want = x.astype(np.float64) @ S.dense_full(tr, suh, svh, n)
    got = S.project_f64(x, tr, suh, svh, n)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    check(rel < 1e-12, f"project_f64 == x @ dense_full  (rel {rel:.1e})")
    r16 = S.project(x, tr, suh, svh, n)
    rel16 = np.linalg.norm(r16 - want) / np.linalg.norm(want)
    check(rel16 < 3e-3, f"project (sushi's fp16 roundings) within fp16 noise  (rel {rel16:.1e})")


def test_pack(pack: str, rng) -> None:
    print(f"[6] a real expert from {pack}")
    st = S.SafeTensors(os.path.join(pack, "model-layer-00.safetensors"))
    pre = "model.layers.0.mlp.switch_mlp"
    groups = sorted({k.split(".")[6] for k in st.keys() if k.startswith(pre)}, key=lambda g: int(g[1:]))
    sizes = {g: st.get(f"{pre}.gate_proj.{g}.suh").shape[0] for g in groups}
    print(f"      layer 0 rate groups: " + ", ".join(
        f"{g}: {sizes[g]} experts at n={st.get(f'{pre}.gate_proj.{g}.trellis_pm').shape[-1]}" for g in groups))
    check(sum(sizes.values()) == 384, f"groups cover the 384 routed experts ({sum(sizes.values())})")
    g = groups[-1]

    def bank(proj, e):
        tpm = st.get(f"{pre}.{proj}.{g}.trellis_pm")[e]
        return (S.from_pair_major(tpm), st.get(f"{pre}.{proj}.{g}.suh")[e], st.get(f"{pre}.{proj}.{g}.svh")[e],
                tpm.shape[-1])

    banks = [bank(p, 0) for p in ("gate_proj", "up_proj", "down_proj")]
    check([b[0].shape[:2] for b in banks] == [(320, 144), (320, 144), (144, 320)],
          f"bank grids gate/up [320, 144], down [144, 320]: {[b[0].shape[:2] for b in banks]}")
    w = S.dense_full(*banks[0])
    check(np.isfinite(w).all(), f"gate decodes finite; |w| rms {np.sqrt((w ** 2).mean()):.2e}, max {np.abs(w).max():.2e}")
    x = rng.standard_normal((1, 5120)).astype(np.float32)
    y = S.expert_f64(x, *banks)
    check(np.isfinite(y).all() and 0 < np.abs(y).max() < 1e4, f"expert output finite, rms {np.sqrt((y ** 2).mean()):.3e}")
    st.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", help="directory of the downloaded STQ pack (optional check [6])")
    args = ap.parse_args()
    rng = np.random.default_rng(0x5170)
    test_fixture()
    test_layouts(rng)
    test_hadamard()
    test_projection(rng)
    if args.pack:
        test_pack(args.pack, rng)
    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
