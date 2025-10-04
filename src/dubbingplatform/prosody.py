import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf
import parselmouth

logger = logging.getLogger(__name__)


@dataclass
class ProsodyStats:
	pitch_rmse: float
	duration_ratio: float


def _extract_pitch(y: np.ndarray, sr: int) -> np.ndarray:
	# Use Parselmouth for robust pitch tracking; return Hz per frame
	pm = parselmouth.Sound(y, sampling_frequency=sr)
	pitch = pm.to_pitch_cc().selected_array['frequency']
	return pitch.astype(np.float32)


def compute_prosody_alignment(ref_wav: Path, hyp_wav: Path) -> ProsodyStats:
	y_ref, sr_ref = librosa.load(ref_wav, sr=16000)
	y_hyp, sr_hyp = librosa.load(hyp_wav, sr=16000)
	p_ref = _extract_pitch(y_ref, 16000)
	p_hyp = _extract_pitch(y_hyp, 16000)
	min_len = min(len(p_ref), len(p_hyp)) or 1
	rmse = float(np.sqrt(np.mean((p_ref[:min_len] - p_hyp[:min_len]) ** 2)))
	duration_ratio = float(len(y_hyp) / max(1, len(y_ref)))
	return ProsodyStats(pitch_rmse=rmse, duration_ratio=duration_ratio)


def match_prosody(ref_wav: Path, hyp_wav: Path, out_wav: Path) -> Path:
	"""Simple time-stretch and pitch-shift hyp to better align to ref."""
	y_ref, sr = librosa.load(ref_wav, sr=16000)
	y_hyp, _ = librosa.load(hyp_wav, sr=16000)
	# Duration match
	ratio = (len(y_ref) + 1e-9) / (len(y_hyp) + 1e-9)
	y_time = librosa.effects.time_stretch(y_hyp, rate=ratio)
	# Pitch alignment via mean f0 difference
	p_ref = _extract_pitch(y_ref, 16000)
	p_hyp = _extract_pitch(y_time, 16000)
	ref_f0 = float(np.nanmean(p_ref[p_ref > 0])) if np.any(p_ref > 0) else 0.0
	hyp_f0 = float(np.nanmean(p_hyp[p_hyp > 0])) if np.any(p_hyp > 0) else 0.0
	semitones = 0.0
	if ref_f0 > 0 and hyp_f0 > 0:
		semitones = 12.0 * np.log2((ref_f0 + 1e-9) / (hyp_f0 + 1e-9))
	y_pitch = librosa.effects.pitch_shift(y_time, sr=16000, n_steps=semitones)
	sf.write(out_wav, y_pitch, 16000)
	return out_wav
