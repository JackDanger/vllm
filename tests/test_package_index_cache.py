# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.metadata
import os
import sys

from vllm import package_index_cache


def test_the_mapping_is_computed_once_per_environment_and_again_when_a_path_changes(tmp_path, monkeypatch):
    calls = []

    def compute():
        calls.append(1)
        return {"torch": ["torch"], "yaml": ["PyYAML"]}

    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(sys, "path", [str(site)])
    monkeypatch.setattr(importlib.metadata, "packages_distributions", compute)
    package_index_cache.install()
    first = importlib.metadata.packages_distributions()
    assert importlib.metadata.packages_distributions() == first == compute()
    assert len(calls) == 2
    os.utime(site, ns=(1, 1))
    assert importlib.metadata.packages_distributions() == first
    assert len(calls) == 3
