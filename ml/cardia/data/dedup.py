"""Find repeated recordings in HLS-CMDS so splits can keep them together.

Many ``Mix/`` heart and lung sources are byte-for-byte re-uses of each other or
of an ``HS/``/``LS/`` recording, sometimes under a different location label
(e.g. ``H0062`` "RMA" == ``H0136`` "RUSB"). Grouping only by mixed-recording id
lets the same audio land in train and test. Two clips are duplicates when the
peak normalised cross-correlation of their first ``SECONDS`` at ``RATE`` Hz is
at least ``THRESHOLD``; on HLS-CMDS duplicates score ~1.0 and the next-closest
pairs stay below ~0.5.
"""
from __future__ import annotations

import json
import os
from math import gcd
from typing import Dict, List, Optional

import numpy as np

RATE = 2000
SECONDS = 10
THRESHOLD = 0.9


def _fingerprint(path: str) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    g = gcd(int(sr), RATE)
    y = resample_poly(y, RATE // g, int(sr) // g)[: RATE * SECONDS].astype(np.float32)
    return (y - y.mean()) / (y.std() + 1e-9)


def family(sample_id: str, path: str) -> str:
    """Only compare clips that can be the same kind of audio (heart, lung, mixture)."""
    top = os.path.basename(os.path.dirname(path)).upper()
    if top == "HS" or (top != "LS" and sample_id.startswith("H")):
        return "heart"
    if top == "LS" or sample_id.startswith("L"):
        return "lung"
    return "mix"


def duplicate_pairs(paths: Dict[str, str], threshold: float = THRESHOLD) -> List[list]:
    """Return ``[a, b, score]`` for every pair of clips at or above ``threshold``."""
    by_family: Dict[str, List[str]] = {}
    for sid in sorted(paths):
        by_family.setdefault(family(sid, paths[sid]), []).append(sid)
    pairs: List[list] = []
    for ids in by_family.values():
        if len(ids) < 2:
            continue
        x = [_fingerprint(paths[s]) for s in ids]
        lens = np.array([len(v) for v in x])
        n_fft = 1 << int(np.ceil(np.log2(2 * lens.max())))
        spec = np.stack([np.fft.rfft(v, n_fft) for v in x]).astype(np.complex64)
        for i in range(len(ids) - 1):
            xc = np.fft.irfft(spec[i][None] * np.conj(spec[i + 1:]), n_fft).max(axis=1)
            score = xc / np.minimum(lens[i], lens[i + 1:])
            for j in np.nonzero(score >= threshold)[0]:
                pairs.append([ids[i], ids[i + 1 + j], round(float(score[j]), 4)])
    return pairs


def cached_duplicate_pairs(paths: Dict[str, str], cache_path: Optional[str] = None,
                           threshold: float = THRESHOLD) -> List[list]:
    key = {"threshold": threshold, "rate": RATE, "seconds": SECONDS,
           "files": {s: os.path.getsize(p) for s, p in sorted(paths.items())}}
    if cache_path and os.path.isfile(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if cached.get("key") == key:
            return cached["pairs"]
    pairs = duplicate_pairs(paths, threshold)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump({"key": key, "pairs": pairs}, f, indent=0)
    return pairs


def merge_groups(groups: Dict[str, str], pairs: List[list]) -> Dict[str, str]:
    """Union existing groups with duplicate pairs; returns sample_id -> merged group.

    The merged label is the smallest original group label in the component, so
    groups without duplicates keep their label.
    """
    parent: Dict[str, str] = {}

    def find(k: str) -> str:
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for sid, g in groups.items():
        union("s:" + sid, "g:" + g)
    for a, b, _ in pairs:
        if a in groups and b in groups:
            union("s:" + a, "s:" + b)
    label: Dict[str, str] = {}
    for sid, g in groups.items():
        r = find("s:" + sid)
        label[r] = min(label.get(r, g), g)
    return {sid: label[find("s:" + sid)] for sid in groups}
