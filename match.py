

from __future__ import annotations

import os
import re
import glob
from difflib import SequenceMatcher

from mtl import config as C


_JUNK = re.compile(
    r"\b(rs\d+|rm\d+|si\d+|take|takes|mono|stereo|mix|remaster(ed)?|\d{4}|demo|"
    r"edit|version|remix|alternate|outtake|session|backing|track|instrumental|"
    r"reprise|us|uk|anthology|original|first|second|new)\b", re.I)

_ALT = re.compile(
    r"(rs\d+|rm\d+|si\d+|take|demo|outtake|anthology|original|session|"
    r"rehearsal|alternate|backing|movie|making|songtrack|naked)", re.I)

MATCH_THRESHOLD = 0.86


def _spaced(name: str) -> str:
    
    t = os.path.splitext(os.path.basename(name))[0].replace("_", " ")
    t = re.sub(r"\(.*?\)", " ", t)             # drop "(Remastered 2009)" etc.
    t = re.sub(r"^\s*\d+\s*[-_]*\s*", " ", t)   # drop leading "102_" / "05_-_"
    return t


def _norm(name: str) -> str:
    
    t = _JUNK.sub(" ", _spaced(name))
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def is_alternate(name: str) -> bool:
    
    return bool(_ALT.search(_spaced(name)))


def index_annotations() -> list:
    index = []
    for album in sorted(os.listdir(C.CHORDLAB_DIR)):
        album_path = os.path.join(C.CHORDLAB_DIR, album)
        if not os.path.isdir(album_path):
            continue
        for fname in sorted(os.listdir(album_path)):
            if fname.lower().endswith(".lab"):
                song_id = f"{album}/{os.path.splitext(fname)[0]}"
                index.append((_norm(fname), song_id,
                              os.path.join(album_path, fname)))
    return index


def match_audio(audio_path: str, index: list):
    
    sig = _norm(audio_path)
    best_r, best = 0.0, None
    for asig, song_id, lab_path in index:
        if not asig:
            continue
        if sig == asig:
            return lab_path, song_id, 1.0
        r = SequenceMatcher(None, sig, asig).ratio()
        if asig in sig or sig in asig:          # containment -> strong signal
            r = max(r, 0.92)
        if r > best_r:
            best_r, best = r, (lab_path, song_id)
    if best_r >= MATCH_THRESHOLD:
        return best[0], best[1], best_r
    return None, None, best_r
