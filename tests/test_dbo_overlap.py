# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.models.hy_v4_flash.gfx906.microbatch import DBO_MIN_HIDDEN, hidden_fraction, overlap_verdict


def test_a_collective_run_entirely_beside_a_longer_computation_is_fully_hidden():
    assert hidden_fraction(collective_s=3.0, compute_s=4.0, together_s=4.0) == 1.0


def test_a_collective_serialized_behind_the_computation_hides_nothing():
    assert hidden_fraction(collective_s=3.0, compute_s=4.0, together_s=7.0) == 0.0


def test_partial_overlap_is_the_saved_time_over_the_shorter_of_the_two():
    assert hidden_fraction(collective_s=4.0, compute_s=2.0, together_s=5.0) == pytest.approx(0.5)


def test_timing_noise_past_either_bound_is_clamped():
    assert hidden_fraction(collective_s=3.0, compute_s=3.0, together_s=2.5) == 1.0
    assert hidden_fraction(collective_s=3.0, compute_s=3.0, together_s=6.5) == 0.0
    assert hidden_fraction(collective_s=0.0, compute_s=3.0, together_s=3.0) == 0.0


def test_the_worst_rank_decides_for_every_rank():
    keep, worst = overlap_verdict([0.95, 0.9, 0.2, 0.97])
    assert not keep
    assert worst == 0.2


def test_every_rank_at_or_above_the_minimum_keeps_the_split():
    assert overlap_verdict([DBO_MIN_HIDDEN, 0.8, 0.9, 1.0]) == (True, DBO_MIN_HIDDEN)
