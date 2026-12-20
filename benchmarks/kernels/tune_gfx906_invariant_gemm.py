# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import json
import sys
import time

import torch

from vllm.model_executor.layers.gfx906_invariant_gemm import K_LAYOUTS, LANES, ROW_BUCKETS, invariant_gemm_with
from vllm.model_executor.layers.gfx906_skinny_gemm import MAX_ROWS, skinny_gemm

CANDIDATE_K_LAYOUTS = [(4, 16, 1), (2, 32, 1), (1, 64, 1), (4, 8, 2), (2, 16, 2), (4, 4, 4), (1, 16, 4)]
DECODE_WEIGHT = {1: 8.0, 2: 2.0, 4: 8.0}
PREFILL_BUCKET = 2048


def timed_ms(fn, repeats: int) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def tilings(layout: tuple[int, int, int], rows: int):
    vec, wk, warps_k = layout
    lanes = LANES // wk
    for block_rows in ([rows] if rows <= 16 else [16, 32, 64]):
        wm = 1
        while wm <= min(lanes, block_rows):
            tm = block_rows // wm
            if tm <= 8:
                for tn in (1, 2, 4):
                    if tn * tm * vec > 64:
                        continue
                    for unroll in (1, 2):
                        for warps in (warps_k, 2 * warps_k, 4 * warps_k):
                            if warps <= 8:
                                yield tn, tm, lanes // wm, wm, unroll, warps
            wm *= 2


def baseline_ms(x, weight, repeats):
    if x.shape[0] <= MAX_ROWS:
        return timed_ms(lambda: skinny_gemm(x, weight, None), repeats)
    return timed_ms(lambda: torch.nn.functional.linear(x, weight), repeats)


def tune_shape(n: int, k: int, repeats: int) -> tuple[dict, list[str]]:
    weight = (torch.randn(n, k, device="cuda") * 0.02).half()
    x_all = torch.randn(PREFILL_BUCKET, k, device="cuda").half()
    best_layout, best_cost, report = None, float("inf"), []
    for layout in [K_LAYOUTS[(n, k)]] if (n, k) in K_LAYOUTS else CANDIDATE_K_LAYOUTS:
        tiles, cost = {}, 0.0
        for bucket in ROW_BUCKETS:
            x = x_all[:bucket]
            y = torch.empty(bucket, n, dtype=torch.float16, device="cuda")
            best = None
            for tiling in tilings(layout, bucket):
                try:
                    ms = timed_ms(lambda: invariant_gemm_with(x, weight, None, y, layout, tiling), repeats)
                except Exception:
                    continue
                if best is None or ms < best[0]:
                    best = (ms, tiling)
            if best is None:
                cost = float("inf")
                break
            tiles[str(bucket)] = list(best[1])
            cost += best[0] * DECODE_WEIGHT.get(bucket, 1.0)
            report.append(f"{n}x{k} layout {layout} rows {bucket}: {best[0]:.4f} ms {best[1]}")
        if cost < best_cost:
            best_layout, best_cost, best_tiles = layout, cost, tiles
    for bucket in ROW_BUCKETS:
        x = x_all[:bucket]
        y = torch.empty(bucket, n, dtype=torch.float16, device="cuda")
        chosen = tuple(best_tiles[str(bucket)])
        ms = timed_ms(lambda: invariant_gemm_with(x, weight, None, y, best_layout, chosen), repeats)
        report.append(f"{n}x{k} chosen {best_layout} rows {bucket}: invariant {ms:.4f} ms, "
                      f"current path {baseline_ms(x, weight, repeats):.4f} ms")
    return {"k_layout": list(best_layout), "tiles": best_tiles}, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune the row-invariant gfx906 fp16 GEMM's K layout and tilings")
    parser.add_argument("shapes", help="comma-separated NxK weight shapes")
    parser.add_argument("out", help="tiles JSON to write")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    table = {}
    for shape in args.shapes.split(","):
        n, k = (int(v) for v in shape.split("x"))
        table[shape], report = tune_shape(n, k, args.repeats)
        print("\n".join(report), flush=True)
    with open(args.out, "w") as handle:
        json.dump(table, handle, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
