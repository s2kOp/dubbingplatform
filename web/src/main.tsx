import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import axios from "axios";

function App() {
	const [file, setFile] = useState<File | null>(null);
	const [src, setSrc] = useState<string>("en");
	const [tgt, setTgt] = useState<string>("hi");
	const [translate, setTranslate] = useState<boolean>(true);
	const [result, setResult] = useState<Record<string, string> | null>(null);

	const onSubmit = async (e: React.FormEvent) => {
		e.preventDefault();
		if (!file) return;
		const form = new FormData();
		form.append("file", file);
		form.append("src", src);
		form.append("tgt", tgt);
		form.append("translate", String(translate));
		const res = await axios.post("/api/upload", form, {
			headers: { "Content-Type": "multipart/form-data" },
		});
		setResult(res.data);
	};

	return (
		<div style={{ padding: 24, fontFamily: "sans-serif" }}>
			<h2>Free & Open-Source Indian Language Dubbing Platform</h2>
			<form onSubmit={onSubmit}>
				<input type="file" accept="video/*" onChange={e => setFile(e.target.files?.[0] ?? null)} />
				<div>
					<label>Source:</label>
					<input value={src} onChange={e => setSrc(e.target.value)} />
					<label>Target:</label>
					<input value={tgt} onChange={e => setTgt(e.target.value)} />
					<label><input type="checkbox" checked={translate} onChange={e => setTranslate(e.target.checked)} /> Translate</label>
				</div>
				<button type="submit">Run Pipeline</button>
			</form>
			{result && (
				<div>
					<h3>Outputs</h3>
					<ul>
						{Object.entries(result).map(([k, v]) => (
							<li key={k}><a href={`/api/download?path=${encodeURIComponent(v)}`} target="_blank">{k}</a></li>
						))}
					</ul>
				</div>
			)}
		</div>
	);
}

const container = document.getElementById("root")!;
createRoot(container).render(<App />);

