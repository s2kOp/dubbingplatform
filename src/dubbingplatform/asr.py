from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Literal

import numpy as np
import srt

try:
	import torch  # type: ignore
except Exception:  # pragma: no cover
	torch = None  # type: ignore

try:
	import whisper  # type: ignore
except Exception as exc:  # pragma: no cover
	raise RuntimeError(
		"openai-whisper is required. Please install dependencies from requirements.txt"
	) from exc


@dataclass
class TranscriptionSegment:
	id: int
	start: float
	end: float
	text: str


@dataclass
class TranscriptionResult:
	segments: List[TranscriptionSegment]
	language: Optional[str]
	text: str

	def to_srt(self) -> str:
		"""Serialize to SRT string."""
		subs = []
		for seg in self.segments:
			subs.append(
				srt.Subtitle(
					index=seg.id + 1,
					start=srt.srt_timestamp_to_timedelta(srt.timedelta_to_srt_timestamp(np.timedelta64(int(seg.start * 1000), 'ms'))),
					end=srt.srt_timestamp_to_timedelta(srt.timedelta_to_srt_timestamp(np.timedelta64(int(seg.end * 1000), 'ms'))),
					content=seg.text.strip(),
				)
			)
		return srt.compose(subs)

	def to_json(self) -> str:
		return json.dumps(
			{
				"language": self.language,
				"text": self.text,
				"segments": [
					{"id": s.id, "start": s.start, "end": s.end, "text": s.text}
					for s in self.segments
				],
			},
			ensure_ascii=False,
			indent=2,
		)


def _select_device(prefer_cuda: bool = True) -> str:
	if prefer_cuda and torch is not None and torch.cuda.is_available():  # type: ignore[attr-defined]
		return "cuda"
	return "cpu"


def transcribe_whisper(
	audio_path: str | Path,
	model_size: Literal[
		"tiny","base","small","medium","large","large-v2","large-v3"
	] = "large-v3",
	language: Optional[str] = None,
	prefer_cuda: bool = True,
	verbose: bool = False,
) -> TranscriptionResult:
	"""Transcribe an audio file using Whisper with word-level timestamps.

	Returns structured segments, text, and language.
	"""
	device = _select_device(prefer_cuda=prefer_cuda)
	model = whisper.load_model(model_size, device=device)
	result = model.transcribe(str(audio_path), language=language, verbose=verbose)

	segments: List[TranscriptionSegment] = []
	for i, seg in enumerate(result.get("segments", [])):
		segments.append(
			TranscriptionSegment(
				id=i,
				start=float(seg.get("start", 0.0)),
				end=float(seg.get("end", 0.0)),
				text=str(seg.get("text", "")),
			)
		)
	return TranscriptionResult(
		segments=segments,
		language=result.get("language"),
		text=result.get("text", "").strip(),
	)


def save_transcripts(
	result: TranscriptionResult,
	out_srt: Optional[str | Path] = None,
	out_json: Optional[str | Path] = None,
	create_dirs: bool = True,
) -> None:
	if out_srt:
		out_path = Path(out_srt)
		if create_dirs:
			out_path.parent.mkdir(parents=True, exist_ok=True)
		out_path.write_text(result.to_srt(), encoding="utf-8")
	if out_json:
		out_path = Path(out_json)
		if create_dirs:
			out_path.parent.mkdir(parents=True, exist_ok=True)
		out_path.write_text(result.to_json(), encoding="utf-8")
