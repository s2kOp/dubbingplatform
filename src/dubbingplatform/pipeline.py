import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

from .audio import extract_audio
from .separation import DemucsSeparator
from .asr import transcribe_whisper, save_transcripts, TranscriptionResult
from .translate import IndicTrans2Translator
from .diarize import Diarizer, SpeakerTurn
from .emotion import EmotionDetector
from .tts import TTSGenerator, SpeakerProfile
from .prosody import match_prosody
from .lipsync import Wav2Lip
from .mix import mix_speech_and_music

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
	ffmpeg_sr: int = 16000
	ffmpeg_channels: int = 1
	whisper_model: str = "large-v3"
	whisper_language: Optional[str] = None
	prefer_cuda: bool = True
	demucs_model: str = "htdemucs"
	translate_src_lang: Optional[str] = None
	translate_tgt_lang: Optional[str] = None
	diarization_model: str = "pyannote/speaker-diarization-3.1"
	emotion_model: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
	tts_engine: str = "xtts"
	speaker_profiles: Dict[str, SpeakerProfile] | None = None
	wav2lip_repo: Optional[Path] = None


class DubbingPipeline:
	def __init__(self, config: PipelineConfig) -> None:
		self.config = config
		self.separator = DemucsSeparator(model_name=config.demucs_model)
		self.diarizer = Diarizer(model=config.diarization_model)
		self.emotion = EmotionDetector(model_name=config.emotion_model)
		self.tts = TTSGenerator(engine=config.tts_engine)
		self.wav2lip = Wav2Lip(config.wav2lip_repo) if config.wav2lip_repo else None
		self.translator = None

	def run(
		self,
		input_video: str | Path,
		work_dir: str | Path,
		translate: bool = False,
	) -> Dict[str, Path]:
		work_dir = Path(work_dir)
		work_dir.mkdir(parents=True, exist_ok=True)

		logger.info("[1/9] Extracting audio via FFmpeg")
		audio_path = work_dir / f"{Path(input_video).stem}_{self.config.ffmpeg_sr}hz_{self.config.ffmpeg_channels}ch.wav"
		extract_audio(
			input_video=input_video,
			output_audio=audio_path,
			sample_rate=self.config.ffmpeg_sr,
			channels=self.config.ffmpeg_channels,
		)

		logger.info("[2/9] Source separation via Demucs")
		stems = self.separator.separate(audio_path, work_dir / "stems")
		speech_audio = stems.get("vocals", audio_path)
		music_audio = stems.get("other", audio_path)

		logger.info("[3/9] Diarization via pyannote.audio")
		turns: List[SpeakerTurn] = self.diarizer.run(speech_audio)
		turns = sorted(turns, key=lambda t: (t.start, t.end))

		logger.info("[4/9] ASR via Whisper %s", self.config.whisper_model)
		asr_result: TranscriptionResult = transcribe_whisper(
			audio_path=speech_audio,
			model_size=self.config.whisper_model,
			language=self.config.whisper_language,
			prefer_cuda=self.config.prefer_cuda,
		)
		out_srt = work_dir / f"{Path(input_video).stem}.srt"
		out_json = work_dir / f"{Path(input_video).stem}.json"
		save_transcripts(asr_result, out_srt=out_srt, out_json=out_json)

		logger.info("[5/9] Emotion detection aligned to speaker turns")
		segments = [(t.start, t.end) for t in turns]
		emotions = self.emotion.predict_segments(speech_audio, segments)

		logger.info("Aligning ASR segments to speaker turns")
		per_speaker_text: Dict[str, List[tuple[float, float, str]]] = {}
		for t in turns:
			per_speaker_text.setdefault(t.speaker, [])
		for seg in asr_result.segments:
			for t in turns:
				start = max(seg.start, t.start)
				end = min(seg.end, t.end)
				if end > start:
					per_speaker_text[t.speaker].append((start, end, seg.text))

		translated_per_speaker: Dict[str, List[tuple[float, float, str]]] = per_speaker_text
		if translate and self.config.translate_src_lang and self.config.translate_tgt_lang:
			logger.info("[6/9] Translating per-speaker text via IndicTrans2")
			if self.translator is None:
				self.translator = IndicTrans2Translator()
			translated_per_speaker = {}
			for spk, chunks in per_speaker_text.items():
				texts = [c[2] for c in chunks]
				if not texts:
					translated_per_speaker[spk] = []
					continue
				out_texts = self.translator.translate(texts, self.config.translate_src_lang, self.config.translate_tgt_lang)
				translated_per_speaker[spk] = [(chunks[i][0], chunks[i][1], out_texts[i]) for i in range(len(chunks))]

		logger.info("[7/9] Synthesizing per-speaker audio with emotion & prosody")
		profiles = self.config.speaker_profiles or {}
		per_speaker_wavs: Dict[str, Path] = {}
		per_speaker_dir = work_dir / "dubbed_per_speaker"
		per_speaker_dir.mkdir(parents=True, exist_ok=True)
		# Emotion map for quick lookup
		emo_spans: Dict[tuple[float, float], str] = {(e.start, e.end): e.emotion for e in emotions}
		for spk, chunks in translated_per_speaker.items():
			profile = profiles.get(spk, SpeakerProfile(name=spk, language=self.config.translate_tgt_lang or (self.config.whisper_language or "en")))
			out_wav = per_speaker_dir / f"{spk}.wav"
			from pydub import AudioSegment
			combined = AudioSegment.silent(duration=0)
			for (start, end, text) in chunks:
				emo = "neutral"
				for (es, ee), em in emo_spans.items():
					if not (ee <= start or es >= end):
						emo = em
						break
				chunk_raw = per_speaker_dir / f"{spk}_{int(start*1000)}_{int(end*1000)}.raw.wav"
				chunk_matched = per_speaker_dir / f"{spk}_{int(start*1000)}_{int(end*1000)}.matched.wav"
				self.tts.synthesize(text=text, profile=profile, emotion=emo, out_path=chunk_raw)
				# Prosody match each chunk against original speech window
				ref_chunk = per_speaker_dir / f"ref_{int(start*1000)}_{int(end*1000)}.wav"
				from pydub import AudioSegment as AS
				ref_seg = AS.from_wav(speech_audio)[int(start*1000):int(end*1000)]
				ref_seg.export(ref_chunk, format="wav")
				match_prosody(ref_chunk, chunk_raw, chunk_matched)
				combined += AS.from_wav(chunk_matched)
			combined.export(out_wav, format="wav")
			per_speaker_wavs[spk] = out_wav

		logger.info("[8/9] Mixing dubbed speech with background music")
		mixed_out = work_dir / f"{Path(input_video).stem}.mixed.wav"
		mix_speech_and_music(
			speech_wav=list(per_speaker_wavs.values())[0] if per_speaker_wavs else speech_audio,
			music_wav=music_audio,
			out_wav=mixed_out,
		)

		outputs: Dict[str, Path] = {"audio": audio_path, "srt": out_srt, "json": out_json, "mixed": mixed_out}
		outputs.update({f"stem_{k}": v for k, v in stems.items()})
		outputs.update({f"dubbed_{k}": v for k, v in per_speaker_wavs.items()})

		# Optional lip-sync video if Wav2Lip is configured
		if self.wav2lip is not None:
			logger.info("[9/9] Generating lip-synced video via Wav2Lip")
			ls_out = work_dir / f"{Path(input_video).stem}.lipsynced.mp4"
			self.wav2lip.synthesize(Path(input_video), mixed_out, ls_out)
			outputs["lipsynced_video"] = ls_out

		logger.info("Pipeline completed with prosody, mixing, and optional lip-sync")
		return outputs
