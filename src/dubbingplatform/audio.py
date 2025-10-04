import subprocess
import shutil
from pathlib import Path
from typing import Optional, List


class FFmpegNotFoundError(RuntimeError):
	pass


def _ensure_ffmpeg_available() -> None:
	"""Ensure ffmpeg is available in PATH."""
	if shutil.which("ffmpeg") is None:
		raise FFmpegNotFoundError(
			"ffmpeg not found. Install FFmpeg and ensure it is in your PATH."
		)


def build_ffmpeg_extract_cmd(
	input_video: Path,
	output_audio: Path,
	sample_rate: int = 16000,
	channels: int = 1,
	start_time: Optional[float] = None,
	end_time: Optional[float] = None,
	extra_args: Optional[List[str]] = None,
) -> List[str]:
	"""Build the ffmpeg command for audio extraction.

	Args:
		input_video: Source video file.
		output_audio: Destination audio file (e.g., .wav).
		sample_rate: Target sampling rate in Hz.
		channels: Number of audio channels (1 mono, 2 stereo).
		start_time: Optional start time in seconds.
		end_time: Optional end time in seconds.
		extra_args: Extra ffmpeg args (advanced users).

	Returns:
		List of command tokens for subprocess.
	"""
	cmd: List[str] = ["ffmpeg", "-y"]
	if start_time is not None:
		cmd += ["-ss", str(start_time)]
	cmd += ["-i", str(input_video)]
	if end_time is not None:
		# Use -to as duration end relative to start when -ss is before -i
		cmd += ["-to", str(end_time if start_time is None else end_time - start_time)]
	cmd += [
		"-vn",
		"-acodec",
		"pcm_s16le",
		"-ar",
		str(sample_rate),
		"-ac",
		str(channels),
	]
	if extra_args:
		cmd += extra_args
	cmd += [str(output_audio)]
	return cmd


def extract_audio(
	input_video: str | Path,
	output_audio: str | Path,
	sample_rate: int = 16000,
	channels: int = 1,
	start_time: Optional[float] = None,
	end_time: Optional[float] = None,
	create_dirs: bool = True,
) -> Path:
	"""Extract audio from a video using FFmpeg.

	Raises FFmpegNotFoundError if ffmpeg is not available.
	Raises CalledProcessError if ffmpeg exits with non-zero status.
	"""
	_ensure_ffmpeg_available()
	in_path = Path(input_video)
	out_path = Path(output_audio)
	if create_dirs:
		out_path.parent.mkdir(parents=True, exist_ok=True)
	cmd = build_ffmpeg_extract_cmd(
		input_video=in_path,
		output_audio=out_path,
		sample_rate=sample_rate,
		channels=channels,
		start_time=start_time,
		end_time=end_time,
	)
	subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	return out_path
