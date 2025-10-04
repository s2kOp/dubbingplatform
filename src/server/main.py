import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from dubbingplatform.pipeline import DubbingPipeline, PipelineConfig

app = FastAPI()
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO)


@app.post("/api/upload")
async def upload_video(
	file: UploadFile = File(...),
	src: Optional[str] = Form(None),
	tgt: Optional[str] = Form(None),
	translate: bool = Form(False),
):
	work_dir = Path("runs") / Path(file.filename).stem
	work_dir.mkdir(parents=True, exist_ok=True)
	input_path = work_dir / file.filename
	with open(input_path, "wb") as f:
		f.write(await file.read())

	cfg = PipelineConfig(
		translate_src_lang=src,
		translate_tgt_lang=tgt,
	)
	pipe = DubbingPipeline(cfg)
	outputs = pipe.run(input_path, work_dir, translate=translate)
	return JSONResponse({k: str(v) for k, v in outputs.items()})


@app.get("/api/download")
async def download(path: str):
	return FileResponse(path)

