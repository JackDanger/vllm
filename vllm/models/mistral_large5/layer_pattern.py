# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
MIXERS = {"M": "linear_attention", "*": "full_attention"}
FEED_FORWARDS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    mixers: list[str] = []
    feed_forwards: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in MIXERS:
            mixers.append(MIXERS[symbol])
            feed_forwards.append("none")
        elif symbol in FEED_FORWARDS and feed_forwards and feed_forwards[-1] == "none":
            feed_forwards[-1] = FEED_FORWARDS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: a block is a mixer (M or *) and at most one "
                "feed-forward (- or E)."
            )
    return mixers, feed_forwards


def blocks_of_sublayers(pattern: str) -> list[int]:
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in MIXERS:
            block += 1
        blocks.append(block)
    return blocks
