import logging
from pathlib import Path
from typing import Dict, Optional

import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model as demucs_get_model
from demucs.pretrained import Model
from demucs.audio import AudioFile

logger = logging.getLogger(__name__)


class DemucsSeparator:
	def __init__(self, model_name: str = "htdemucs", device: Optional[str] = None, segment_seconds: float = 30.0) -> None:
		self.model_name = model_name
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		self.segment_seconds = segment_seconds
		logger.info("Loading Demucs model %s on %s", model_name, self.device)
		self.model: Model = demucs_get_model(model_name)
		self.model.to(self.device)
		self.model.eval()

	def separate(self, audio_path: str | Path, out_dir: str | Path) -> Dict[str, Path]:
		"""Separate the input audio into stems: vocals/speech, drums, bass, other.

		Returns a dict mapping stem name to output WAV path.
		"""
		audio_path = Path(audio_path)
		out_dir = Path(out_dir)
		out_dir.mkdir(parents=True, exist_ok=True)

		logger.info("Running Demucs separation on %s", audio_path)
		with AudioFile(audio_path).stream() as stream:
			samples = stream.read(stream.frames)
			samples = samples.mean(0, keepdim=True) if samples.dim() == 2 else samples  # (C, T)
			samples = samples.to(self.device)
			ref = samples.mean(0)
			# Normalize
			s = (samples - ref.mean()) / (ref.std() + 1e-8)

			with torch.inference_mode():
				est = apply_model(self.model, s, split=True, overlap=0.1, progress=False)

			# Denormalize
			test = test * (ref.std() + 1e-8) + ref.mean()

		stems = ["drums", "bass", "other", "vocals"]
		paths: Dict[str, Path] = {}
		for i, name in enumerate(stems):
			stem_path = out_dir / f"{audio_path.stem}_{name}.wav"
			logger.info("Writing stem %s -> %s", name, stem_path)
			AudioFile(stem_path, "w", stream.samplerate).write(test[:, i])
			paths[name] = stem_path
		return paths
