# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A per-environment cache of `importlib.metadata.packages_distributions()`.

transformers calls it while it is imported, and it stats every file every installed distribution
lists: ~4 s of each process\x27s import in the gfx906 serving image, paid by the API server, the engine
core and every spawned worker on each start. Its result depends only on what is installed, so it is
kept as JSON under the vLLM cache root, keyed by the interpreter and by every `sys.path` directory
with its modification time (installing or removing a package changes its directory\x27s). Any failure
to read or write the cache falls back to computing the mapping.
"""
import hashlib
import importlib.metadata
import json
import os
import sys


def _key() -> str:
    entries = []
    for entry in sys.path:
        try:
            entries.append((entry, os.stat(entry or ".").st_mtime_ns))
        except OSError:
            entries.append((entry, None))
    return hashlib.sha256(json.dumps([sys.version, entries]).encode()).hexdigest()[:20]


def _path() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vllm"
    )
    return os.path.join(root, "package_index", f"packages_distributions-{_key()}.json")


def install() -> None:
    compute = importlib.metadata.packages_distributions

    def cached() -> dict[str, list[str]]:
        path = _path()
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
        mapping = compute()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temporary = f"{path}.{os.getpid()}.tmp"
            with open(temporary, "w") as f:
                json.dump(mapping, f)
            os.replace(temporary, path)
        except OSError:
            pass
        return mapping

    importlib.metadata.packages_distributions = cached
