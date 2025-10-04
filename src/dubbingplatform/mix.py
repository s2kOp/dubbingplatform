import logging
from pathlib import Path
from typing import Optional

from pydub import AudioSegment

logger = logging.getLogger(__name__)


def mix_speech_and_music(speech_wav: Path, music_wav: Path, out_wav: Path, speech_gain_db: float = 0.0, music_gain_db: float = -6.0) -> Path:
	"""Simple mixing: lower music, overlay speech, export WAV."""
	speech = AudioSegment.from_wav(speech_wav) + speech_gain_db
	music = AudioSegment.from_wav(music_wav) + music_gain_db
	len_ms = max(len(speech), len(music))
	music = (music * (len_ms // len(music) + 1))[:len_ms]
	mix = music.overlay(speech)
	mix.export(out_wav, format="wav")
	return out_wav
