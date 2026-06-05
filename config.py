

from __future__ import annotations
import os


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "beatles", "audio")
CHORDLAB_DIR = os.path.join(ROOT, "beatles", "annotations", "chordlab", "The Beatles")
OUT_DIR = os.path.join(ROOT, "mtl", "data")
CKPT_PATH = os.path.join(ROOT, "mtl", "mtl_model.pt")


SR = 22050                 # resample everything to this
HOP_LENGTH = 2048          
BINS_PER_OCTAVE = 12
N_OCTAVES = 7
N_BINS = BINS_PER_OCTAVE * N_OCTAVES   
FMIN = 32.70               # C1 in Hz

FRAME_RATE = SR / HOP_LENGTH           # frames per second


PATCH_FRAMES = 100         
PATCH_HOP = 50             



SMOOTH_FRAMES = 9          
MIN_SEG_SEC = 0.6          


N_COMPLEXITY = 3
