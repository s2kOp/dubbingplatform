import logging
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger(__name__)


class IndicTrans2Translator:
	def __init__(self, model_name: str = "ai4bharat/indictrans2-en-indic-1B", device: Optional[str] = None) -> None:
		self.model_name = model_name
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
		logger.info("Loading IndicTrans2 model %s on %s", model_name, self.device)
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
		self.model.eval()

	def translate(self, sentences: List[str], src_lang: str, tgt_lang: str, max_new_tokens: int = 256) -> List[str]:
		"""Translate a list of sentences preserving context as much as possible.

		For longer transcripts, provide chunked sentences to retain context.
		"""
		inputs = self.tokenizer(
			[f"{src_lang}>>{tgt_lang} {s}" for s in sentences],
			return_tensors="pt",
			padding=True,
			truncation=True,
		).to(self.device)
		with torch.inference_mode():
			generated = self.model.generate(
				**inputs,
				max_new_tokens=max_new_tokens,
				num_beams=4,
				length_penalty=1.0,
				no_repeat_ngram_size=3,
			)
		decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
		return [d.strip() for d in decoded]
