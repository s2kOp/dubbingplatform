import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import torch
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class EmotionPrediction:
	start: float
	end: float
	emotion: str
	score: float


class EmotionDetector:
	def __init__(self, model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition", device: Optional[str] = None) -> None:
		self.model_name = model_name
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		logger.info("Loading emotion model %s on %s", model_name, self.device)
		self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
		self.model = AutoModelForAudioClassification.from_pretrained(model_name).to(self.device)
		self.model.eval()

	def predict_segments(self, audio_path: str | Path, segments: List[tuple[float, float]]) -> List[EmotionPrediction]:
		"""Predict primary emotion for each (start, end) segment in seconds."""
		preds: List[EmotionPrediction] = []
		y, sr = librosa.load(str(audio_path), sr=16000)
		for (start, end) in segments:
			start_i = max(0, int(start * sr))
			end_i = min(len(y), int(end * sr))
			clip = y[start_i:end_i]
			if clip.size == 0:
				preds.append(EmotionPrediction(start, end, emotion="neutral", score=0.0))
				continue
			inputs = self.extractor(clip, sampling_rate=sr, return_tensors="pt")
			inputs = {k: v.to(self.device) for k, v in inputs.items()}
			with torch.inference_mode():
				logits = self.model(**inputs).logits
			probs = torch.softmax(logits, dim=-1)[0]
			idx = int(torch.argmax(probs).item())
			label = self.model.config.id2label[idx]
			score = float(probs[idx].item())
			preds.append(EmotionPrediction(start, end, emotion=label, score=score))
		return preds
