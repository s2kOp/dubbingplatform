import argparse
from pathlib import Path

from .pipeline import DubbingPipeline, PipelineConfig


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(
		description="Dubbing pipeline: FFmpeg extract, Demucs separate, Whisper ASR, IndicTrans2 translate",
	)
	p.add_argument("input", help="Input video file path")
	p.add_argument("outdir", help="Output directory for artifacts")
	p.add_argument("--sr", type=int, default=16000, help="Audio sample rate (Hz)")
	p.add_argument("--ch", type=int, default=1, choices=[1, 2], help="Audio channels")
	p.add_argument("--model", default="large-v3", help="Whisper model size")
	p.add_argument("--lang", default=None, help="ASR language code (auto if None)")
	p.add_argument("--cpu", action="store_true", help="Force CPU for ASR/Demucs")
	p.add_argument("--translate", action="store_true", help="Run translation with IndicTrans2")
	p.add_argument("--src", default=None, help="Source language for translation (e.g., en, hi)")
	p.add_argument("--tgt", default=None, help="Target language for translation (e.g., hi, ta)")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	out_dir = Path(args.outdir)
	out_dir.mkdir(parents=True, exist_ok=True)

	cfg = PipelineConfig(
		ffmpeg_sr=args.sr,
		ffmpeg_channels=args.ch,
		whisper_model=args.model,
		whisper_language=args.lang,
		prefer_cuda=not args.cpu,
		translate_src_lang=args.src,
		translate_tgt_lang=args.tgt,
	)
	pipeline = DubbingPipeline(cfg)
	outputs = pipeline.run(
		input_video=args.input,
		work_dir=out_dir,
		translate=args.translate,
	)
	for k, v in outputs.items():
		print(f"{k}: {v}")


if __name__ == "__main__":
	main()
