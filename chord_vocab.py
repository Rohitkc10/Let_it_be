

from __future__ import annotations

NUM_CLASSES = 25
NO_CHORD = 0


_PITCH_CLASS = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

_MINOR_QUALITIES = {
    "min", "minor", "min7", "min6", "min9", "min11", "minmaj7",
    "dim", "dim7", "hdim7", "m", "m7", "m6",
}

_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _parse_root(token: str):
    
    if not token:
        return None, None
   
    for length in (2, 1):
        head = token[:length]
        if head in _PITCH_CLASS:
            return _PITCH_CLASS[head], token[length:]
    return None, None


def chord_to_class(label: str) -> int:
    
    if label is None:
        return NO_CHORD
    label = label.strip()
    if label in ("", "N", "X", "n", "x"):
        return NO_CHORD

    core = label.split("/", 1)[0]

   
    if ":" in core:
        root_tok, qual = core.split(":", 1)
    else:
        root_tok, qual = core, ""

    pc, _ = _parse_root(root_tok)
    if pc is None:
        return NO_CHORD

    qual_key = qual.split("(", 1)[0].strip().lower()

    is_minor = qual_key in _MINOR_QUALITIES
    if is_minor:
        return 13 + pc
    return 1 + pc


def transpose_class(cls: int, k: int) -> int:
    
    if cls == NO_CHORD:
        return NO_CHORD
    if 1 <= cls <= 12:                       # major
        return 1 + ((cls - 1 + k) % 12)
    return 13 + ((cls - 13 + k) % 12)        # minor


def class_to_name(cls: int) -> str:
    
    if cls == NO_CHORD:
        return "N"
    if 1 <= cls <= 12:
        return _PITCH_NAMES[cls - 1]
    if 13 <= cls <= 24:
        return _PITCH_NAMES[cls - 13] + ":min"
    return "?"


if __name__ == "__main__":
    
    samples = ["N", "X", "E:min", "A", "B:7(#9)", "Db:maj", "Bb:min7",
               "C", "F#:dim", "G:sus4", "A/3", "C:maj/5"]
    for s in samples:
        c = chord_to_class(s)
        print(f"{s:12s} -> {c:2d}  ({class_to_name(c)})")
