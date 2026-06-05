

from __future__ import annotations

import os
import math

import numpy as np
import torch
import torch.nn.functional as F
import librosa

from mtl import config as C
from mtl.model import MultiTaskChordNet
from mtl.chord_vocab import NUM_CLASSES, class_to_name
from mtl.build_audio_dataset import compute_cqt, parse_lab, frame_labels_from_lab
from mtl.match import index_annotations, match_audio

_MODEL = None
_DEVICE = None


def _device():
    global _DEVICE
    if _DEVICE is None:
        if torch.cuda.is_available():
            _DEVICE = torch.device("cuda")
        elif torch.backends.mps.is_available():
            _DEVICE = torch.device("mps")
        else:
            _DEVICE = torch.device("cpu")
    return _DEVICE


def load_model():
    """Lazy-load the trained checkpoint once."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not os.path.exists(C.CKPT_PATH):
        raise FileNotFoundError(
            f"No checkpoint at {C.CKPT_PATH}. Train first: "
            f"python -m mtl.train")
    ckpt = torch.load(C.CKPT_PATH, map_location=_device())
    model = MultiTaskChordNet().to(_device())
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _MODEL = model
    return model


def _cqt_from_samples(y, sr):
    """Log-CQT (matching training front-end) from a raw mono float32 buffer."""
    if y is None or y.size < C.HOP_LENGTH * 2:
        return None
    if sr != C.SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=C.SR)
    cqt = librosa.cqt(y, sr=C.SR, hop_length=C.HOP_LENGTH, fmin=C.FMIN,
                      n_bins=C.N_BINS, bins_per_octave=C.BINS_PER_OCTAVE)
    log = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
    log = (log - log.mean()) / (log.std() + 1e-6)
    return log.astype(np.float32)


def predict_live(y, sr):
    """Predict the single dominant chord in a short live mic buffer.
    """
    cqt = _cqt_from_samples(np.asarray(y, dtype=np.float32), sr)
    if cqt is None or cqt.shape[1] < 2:
        return {"label": "N", "conf": 0.0}
    model = load_model()
    with torch.no_grad():
        t = torch.from_numpy(cqt)[None, None].to(_device())
        logits, _ = model(t)
        probs = torch.softmax(logits[0], dim=-1)
        probs = _smooth_probs(probs, C.SMOOTH_FRAMES)
        avg = probs.mean(dim=0)
        conf, cls = avg.max(dim=0)
    return {"label": class_to_name(int(cls.item())), "conf": round(float(conf.item()), 3)}


def _smooth_probs(probs, win):
    """Moving-average the per-frame softmax probabilities along time.
    """
    if win is None or win <= 1:
        return probs
    pad = win // 2
    p = probs.transpose(0, 1).unsqueeze(0)            
    p = F.pad(p, (pad, pad), mode="replicate")
    p = F.avg_pool1d(p, kernel_size=win, stride=1)
    return p.squeeze(0).transpose(0, 1)               

def _enforce_min_duration(classes, frame_rate, min_sec):
    """Absorb chord runs shorter than min_sec into a neighbouring chord.
    """
    classes = classes.copy()
    min_frames = max(1, int(round(min_sec * frame_rate)))
    n = len(classes)
    if n == 0:
        return classes

    def runs_of(arr):
        out, s = [], 0
        for i in range(1, len(arr) + 1):
            if i == len(arr) or arr[i] != arr[s]:
                out.append((s, i))
                s = i
        return out

    changed = True
    while changed:
        changed = False
        runs = runs_of(classes)
        for idx, (a, b) in enumerate(runs):
            if b - a >= min_frames:
                continue
            left_len = runs[idx - 1][1] - runs[idx - 1][0] if idx > 0 else -1
            right_len = runs[idx + 1][1] - runs[idx + 1][0] if idx + 1 < len(runs) else -1
            if left_len < 0 and right_len < 0:
                continue
            pick = classes[a - 1] if left_len >= right_len else classes[b]
            if pick != classes[a]:
                classes[a:b] = pick
                changed = True
        
    return classes


def _segments_from_frames(classes, confs, frame_rate):
    """Merge consecutive equal-class frames into timed chord segments."""
    segs = []
    if len(classes) == 0:
        return segs
    start_i = 0
    for i in range(1, len(classes) + 1):
        if i == len(classes) or classes[i] != classes[start_i]:
            cls = int(classes[start_i])
            seg_conf = float(np.mean(confs[start_i:i]))
            segs.append({
                "start": round(start_i / frame_rate, 3),
                "end": round(i / frame_rate, 3),
                "label": class_to_name(cls),
                "cls": cls,
                "conf": round(seg_conf, 3),
            })
            start_i = i
    return segs


def _complexity_curve(model, cqt_t, frame_rate, win=C.PATCH_FRAMES,
                      hop=C.PATCH_FRAMES // 2):
    """Slide the complexity head across the song -> time series of 3 metrics."""
    T = cqt_t.shape[-1]
    points = []
    if T < win:
        starts = [0]
    else:
        starts = list(range(0, T - win + 1, hop))
        if starts[-1] != T - win:
            starts.append(T - win)
    with torch.no_grad():
        for s in starts:
            chunk = cqt_t[:, :, :, s:s + win]
            _, cplx = model(chunk)
            vals = cplx[0].cpu().numpy().tolist()
            centre = (s + win / 2) / frame_rate
            points.append({
                "time": round(centre, 2),
                "trans": round(vals[0], 4),
                "entropy": round(vals[1], 4),
                "rate": round(vals[2], 4),
            })
    return points


def parse_beats(path: str):
    """Parse an Isophonics beat .txt -> [{time, pos}] (pos in 1..4)."""
    beats = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 1:
                continue
            try:
                t = float(parts[0])
            except ValueError:
                continue
            pos = 1
            if len(parts) >= 2:
                try:
                   
                    pos = int(float(parts[1]))
                except ValueError:
                    pos = 1
            beats.append({"time": round(t, 3), "pos": pos})
    return beats


def beats_for(audio_path: str, lab_path, duration: float):
   
   
    if lab_path:
        beat_path = lab_path.replace(os.sep + "chordlab" + os.sep,
                                     os.sep + "beat" + os.sep)
        beat_path = os.path.splitext(beat_path)[0] + ".txt"
        if os.path.exists(beat_path):
            b = parse_beats(beat_path)
            if b:
                return b
    
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=C.SR, mono=True)
        _, frames = librosa.beat.beat_track(y=y, sr=sr, units="time")
        return [{"time": round(float(t), 3), "pos": (i % 4) + 1}
                for i, t in enumerate(frames)]
    except Exception:
        return []


def analyze(audio_path: str) -> dict:
    """Run the full multi-task analysis on one audio file."""
    model = load_model()
    dev = _device()

    cqt = compute_cqt(audio_path)                  # [N_BINS, T]
    cqt_t = torch.from_numpy(cqt)[None, None].to(dev)  # [1,1,N_BINS,T]
    frame_rate = C.FRAME_RATE
    T = cqt.shape[1]
    duration = T / frame_rate

    
    with torch.no_grad():
        logits, _ = model(cqt_t)                   # [1, T, 25]
        probs = torch.softmax(logits[0], dim=-1)
        probs = _smooth_probs(probs, C.SMOOTH_FRAMES)   # tame frame flicker
        confs, classes = probs.max(dim=-1)
    classes = classes.cpu().numpy()
    confs = confs.cpu().numpy()
    
    classes = _enforce_min_duration(classes, frame_rate, C.MIN_SEG_SEC)
    pred_segments = _segments_from_frames(classes, confs, frame_rate)

    
    curve = _complexity_curve(model, cqt_t, frame_rate)
    if curve:
        overall = {
            "trans": round(float(np.mean([p["trans"] for p in curve])), 4),
            "entropy": round(float(np.mean([p["entropy"] for p in curve])), 4),
            "rate": round(float(np.mean([p["rate"] for p in curve])), 4),
        }
    else:
        overall = {"trans": 0.0, "entropy": 0.0, "rate": 0.0}

    
    gt_segments = []
    lab = None
    try:
        lab, _song_id, _score = match_audio(audio_path, index_annotations())
        if lab:
            for (s, e, label) in parse_lab(lab):
                from mtl.chord_vocab import chord_to_class
                cls = chord_to_class(label)
                gt_segments.append({
                    "start": round(s, 3), "end": round(e, 3),
                    "label": class_to_name(cls), "cls": cls, "raw": label,
                })
    except Exception:
        pass

    beats = beats_for(audio_path, lab, duration)

    return {
        "duration": round(duration, 2),
        "frame_rate": round(frame_rate, 3),
        "n_classes": NUM_CLASSES,
        "predicted": pred_segments,
        "ground_truth": gt_segments,
        "beats": beats,
        "complexity_curve": curve,
        "complexity_overall": overall,
    }


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        
        import glob
        hits = glob.glob(os.path.join(C.AUDIO_DIR, "**", "*.wav"), recursive=True)
        path = hits[0] if hits else None
    if not path:
        raise SystemExit("Provide an audio path.")
    out = analyze(path)
    print(json.dumps({k: (v if not isinstance(v, list) else f"[{len(v)} items]")
                      for k, v in out.items()}, indent=2))
    print("first 5 predicted:", out["predicted"][:5])
    print("overall complexity:", out["complexity_overall"])
