import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class SpeakerProfile:
	name: str
	language: str
	ref_audio: Optional[Path] = None  # reference for voice cloning (XTTS)


class TTSGenerator:
	def __init__(self, engine: str = "xtts", device: Optional[str] = None) -> None:
		self.engine = engine
		self.device = device
		self._init_engine()

	def _init_engine(self) -> None:
		if self.engine == "xtts":
			from TTS.api import TTS
			# XTTS-v2 multilingual/multi-speaker
			self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")
		elif self.engine == "piper":
			# Piper requires specific voice files; expect user to provide voice path per language
			from piper import PiperVoice
			self.PiperVoice = PiperVoice
			self.tts = None
		else:
			raise ValueError("Unsupported TTS engine. Use 'xtts' or 'piper'.")

	def synthesize_xtts(
		self,
		text: str,
		language: str,
		ref_audio: Optional[Path],
		emotion: Optional[str] = None,
		out_path: Optional[Path] = None,
		sample_rate: int = 24000,
	) -> Path:
		# XTTS supports speaker reference for cloning; language code like 'en', 'hi', etc.
		wav = self.tts.tts(
			text=text,
			language=language,
			speaker_wav=str(ref_audio) if ref_audio else None,
			emotion=emotion or "neutral",
		)
		wav = np.asarray(wav, dtype=np.float32)
		out_path = out_path or Path("xtts_out.wav")
		sf.write(out_path, wav, samplerate=sample_rate)
		return out_path

	def synthesize_piper(
		self,
		text: str,
		voice_path: Path,
		out_path: Optional[Path] = None,
		sample_rate: int = 22050,
	) -> Path:
		tts = self.PiperVoice.load(str(voice_path))
		with open(out_path or Path("piper_out.wav"), "wb") as f:
			wav_bytes = tts.synthesize_stream_raw(text)
			f.write(wav_bytes)
		return Path(out_path or "piper_out.wav")

	def synthesize(
		self,
		text: str,
		profile: SpeakerProfile,
		emotion: Optional[str],
		out_path: Path,
		piper_voice_path: Optional[Path] = None,
	) -> Path:
		if self.engine == "xtts":
			return self.synthesize_xtts(text, profile.language, profile.ref_audio, emotion, out_path)
		else:
			if not piper_voice_path:
				raise ValueError("piper_voice_path is required when engine='piper'")
			return self.synthesize_piper(text, piper_voice_path, out_path)
