import json
import logging
import os
import time

import torch

FLAG = "/workspace/.qsa_debug"
HC_EVENTS = "/workspace/.hc_events.jsonl"
MIN_SEQ = 16000
logger = logging.getLogger("vllm.qsa_debug")


def enabled() -> bool:
    return os.path.exists(FLAG) and not torch.cuda.is_current_stream_capturing()


def _rank0() -> bool:
    from vllm.distributed import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def _stats(t: torch.Tensor) -> tuple[float, int]:
    t = t.float()
    finite = torch.isfinite(t)
    absmax = float(t[finite].abs().max()) if bool(finite.any()) else float("nan")
    return round(absmax, 3), int((~finite).sum())


def report_qsa(layer_name, hidden, output, selected, query_start_loc, seq_lens) -> None:
    if not _rank0():
        return
    qsl = query_start_loc.tolist()
    seqs = seq_lens.tolist()
    rows = []
    for r, seq in enumerate(seqs):
        qlen = qsl[r + 1] - qsl[r]
        if qlen <= 2 or seq < MIN_SEQ:
            continue
        last = qsl[r + 1] - 1
        sel = selected[last]
        valid = sel[sel >= 0]
        n = int(valid.numel())
        h_max, h_bad = _stats(hidden[qsl[r]:qsl[r + 1]])
        o_max, o_bad = _stats(output[qsl[r]:qsl[r + 1]])
        rows.append({"req": r, "seq": seq, "qlen": qlen, "nsel": n,
                     "uniq": int(valid.unique().numel()) if n else 0,
                     "min": int(valid.min()) if n else -1, "max": int(valid.max()) if n else -1,
                     "recent": int((valid >= seq - 2048).sum()) if n else 0,
                     "beyond": int((valid >= seq).sum()) if n else 0,
                     "h_max": h_max, "h_bad": h_bad, "o_max": o_max, "o_bad": o_bad})
    if rows:
        logger.warning("QSADBG %s %s", layer_name, json.dumps(rows))


def report_gdn(layer_name, core_attn_out, num_actual_tokens, num_prefill_tokens) -> None:
    if num_prefill_tokens < 512:
        return
    from vllm.distributed.device_communicators.gfx906_host_all_reduce import checksum_retries

    from .ops.hc import non_finite_events, non_finite_zeroed

    o_max, o_bad = _stats(core_attn_out[:num_actual_tokens])
    zeroed_real, zeroed_padding = non_finite_zeroed(core_attn_out.device)
    events = non_finite_events(core_attn_out.device)
    if events:
        _append_hc_events(layer_name, num_actual_tokens, num_prefill_tokens, events)
    logger.warning("GDNDBG %s %s", layer_name, json.dumps(
        {"tokens": num_actual_tokens, "prefill_tokens": num_prefill_tokens, "o_max": o_max, "o_bad": o_bad,
         "hc_zeroed": zeroed_real, "hc_zeroed_padding": zeroed_padding, "hc_events": len(events),
         "ar_retries": checksum_retries(core_attn_out.device)}))


def _append_hc_events(layer_name, tokens, prefill_tokens, events) -> None:
    """One JSON line per report that saw real-token zeroing events, in a file of its own so
    container log line splitting never truncates it."""
    from vllm.distributed import get_tensor_model_parallel_rank

    with open(HC_EVENTS, "a") as f:
        f.write(json.dumps({"time": round(time.time(), 3), "rank": get_tensor_model_parallel_rank(),
                            "reported_at": layer_name, "tokens": tokens, "prefill_tokens": prefill_tokens,
                            "events": events}) + "\n")
