import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
from pyannote.audio import Pipeline as PyannotePipeline

logger = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
	start: float
	end: float
	speaker: str


class Diarizer:
	def __init__(self, model: str = "pyannote/speaker-diarization-3.1", device: Optional[str] = None, hf_token: Optional[str] = None) -> None:
		self.model = model
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		self.hf_token = hf_token or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
		if self.hf_token is None:
			logger.warning("No HuggingFace token found. Some diarization models may require authentication.")
		logger.info("Loading diarization pipeline %s on %s", model, self.device)
		self.pipeline = PyannotePipeline.from_pretrained(model, use_auth_token=self.hf_token)
		self.pipeline.to(self.device)

	def run(self, audio_path: str | Path) -> List[SpeakerTurn]:
		logger.info("Running diarization on %s", audio_path)
		diarization = self.pipeline(str(audio_path))
		turns: List[SpeakerTurn] = []
		for segment, _, speaker in diarization.itertracks(yield_label=True):
			turns.append(SpeakerTurn(start=segment.start, end=segment.end, speaker=str(speaker)))
		return turns
