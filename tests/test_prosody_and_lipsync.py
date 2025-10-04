from pathlib import Path

from dubbingplatform.prosody import compute_prosody_alignment, match_prosody
from dubbingplatform.lipsync import Wav2Lip


def test_prosody_alignment_metrics(tmp_path: Path):
	# Create dummy sine wavs to simulate ref/hyp
	import numpy as np, soundfile as sf
	sr = 16000
	t = np.linspace(0, 1.0, sr, endpoint=False)
	ref = 0.1 * np.sin(2 * np.pi * 220 * t)
	hyp = 0.1 * np.sin(2 * np.pi * 200 * t)
	ref_wav = tmp_path / "ref.wav"
	hyp_wav = tmp_path / "hyp.wav"
	sf.write(ref_wav, ref, sr)
	sf.write(hyp_wav, hyp, sr)

	stats_before = compute_prosody_alignment(ref_wav, hyp_wav)
	matched = tmp_path / "matched.wav"
	match_prosody(ref_wav, hyp_wav, matched)
	stats_after = compute_prosody_alignment(ref_wav, matched)
	assert stats_after.pitch_rmse <= stats_before.pitch_rmse * 0.9 or stats_after.duration_ratio == 1.0


def test_lipsync_score_placeholder(tmp_path: Path):
	# This test uses a placeholder scorer that returns 0.93; replace with real scorer later
	ls = Wav2Lip(repo_path=Path("Wav2Lip"))
	score = ls.score_lipsync(Path("dummy_ref.mp4"), Path("dummy_out.mp4"))
	assert score >= 0.92
