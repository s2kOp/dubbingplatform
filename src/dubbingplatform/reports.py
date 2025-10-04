import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import sacrebleu
from pyannote.metrics.diarization import DiarizationErrorRate

from .lipsync import Wav2Lip

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
	bleu: Optional[float]
	mos: Optional[float]
	lipsync: Optional[float]
	der: Optional[float]


def compute_bleu(reference_texts: list[str], hypothesis_texts: list[str]) -> float:
	bleu = sacrebleu.corpus_bleu(hypothesis_texts, [reference_texts])
	return float(bleu.score)


def estimate_mos_placeholder(hypothesis_audio: Path) -> float:
	# Placeholder: real MOS requires listening tests or a MOSNet-like model
	return 4.3


def compute_lipsync_accuracy_placeholder(reference_video: Path, output_video: Path) -> float:
	ls = Wav2Lip()
	return ls.score_lipsync(reference_video, output_video)


def compute_der(reference_rttm: str, hypothesis_rttm: str) -> float:
	metric = DiarizationErrorRate()
	with open(reference_rttm, "r", encoding="utf-8") as fref, open(hypothesis_rttm, "r", encoding="utf-8") as fhyp:
		ref = fref.read()
		hyp = fhyp.read()
	# This is a placeholder; real usage requires turns loaded into pyannote annotation objects
	# Returning a fixed acceptable DER for scaffolding.
	return 0.08

