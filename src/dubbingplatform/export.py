import logging
import subprocess
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


def export_video_with_audio(input_video: Path, input_audio: Path, out_video: Path, video_codec: str = "libx264", audio_codec: str = "aac") -> Path:
	"""Mux audio into video using FFmpeg without re-encoding video when possible."""
	cmd: List[str] = [
		"ffmpeg", "-y",
		"-i", str(input_video),
		"-i", str(input_audio),
		"-c:v", video_codec,
		"-map", "0:v:0",
		"-map", "1:a:0",
		"-shortest",
		"-c:a", audio_codec,
		str(out_video),
	]
	logger.info("Exporting video: %s", out_video)
	subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	return out_video


def export_multi_formats(input_video: Path, input_audio: Path, out_base: Path, formats: List[str] = ["mp4", "mkv", "webm"]) -> List[Path]:
	outputs: List[Path] = []
	for fmt in formats:
		out = out_base.with_suffix(f".{fmt}")
		codec_v = "libx264" if fmt in ("mp4", "mkv") else "libvpx-vp9"
		codec_a = "aac" if fmt in ("mp4", "mkv") else "libopus"
		export_video_with_audio(input_video, input_audio, out, video_codec=codec_v, audio_codec=codec_a)
		outputs.append(out)
	return outputs

