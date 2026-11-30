"""Optional local server for the LLM Lab: serves the NeuroScape site and traces any
sentences you type through the model, live.

    uv run python llm_server.py            then open http://127.0.0.1:8000

The site itself is static and works without this (it then offers the pre-computed
example traces only). The server listens on localhost only.

  GET  /api/health   model name and size, so the page knows live tracing is available
  POST /api/trace      {"sentences": ["...", ...]} -> one binary trace (see llm_trace.pack)
  POST /api/intervene  {"sentence": "...", "layer": 4, "head": 10} -> a trace holding the sentence
                       twice: re-run with that attention head switched off, and untouched

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import threading

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import ROOT
from llm_trace import DEFAULT_MODEL, MAX_SENTENCES, MAX_TOKENS, intervene, load_llm, trace

app = FastAPI(title="NeuroScape LLM Lab", docs_url=None, redoc_url=None)
state = {"llm": None, "model_id": DEFAULT_MODEL}
lock = threading.Lock()          # one forward pass at a time


class TraceRequest(BaseModel):
    sentences: list[str] = Field(min_length=1, max_length=MAX_SENTENCES)


class InterveneRequest(BaseModel):
    sentence: str = Field(min_length=1, max_length=400)
    layer: int = Field(ge=1)             # transformer layer, 1-based (the floor the head writes into)
    head: int = Field(ge=0)              # attention head, 0-based


def get_llm():
    with lock:
        if state["llm"] is None:
            state["llm"] = load_llm(state["model_id"])
        return state["llm"]


@app.get("/api/health")
def health():
    # Answers immediately; the model is loaded in the background at start-up.
    return {"ok": True, "model": state["model_id"], "loaded": state["llm"] is not None,
            "maxSentences": MAX_SENTENCES, "maxTokens": MAX_TOKENS}


@app.post("/api/trace")
def make_trace(req: TraceRequest):
    sentences = [s.strip()[:400] for s in req.sentences if s.strip()]
    if not sentences:
        raise HTTPException(422, "Type at least one sentence.")
    llm = get_llm()
    try:
        with lock:
            blob = trace(llm, sentences, title="Your text", note="Traced live on this machine.")
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    return Response(blob, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.post("/api/intervene")
def make_intervention(req: InterveneRequest):
    llm = get_llm()
    try:
        with lock:
            blob = intervene(llm, req.sentence, req.layer, req.head, title="One head removed")
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    return Response(blob, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


# The static site. Only the folders the page needs are exposed (not .git or the Python env).
for folder in ("src", "css", "data", "tools", "proposal"):
    app.mount(f"/{folder}", StaticFiles(directory=ROOT / folder, html=True), name=folder)


@app.get("/")
@app.get("/index.html")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/ATTRIBUTION.md")
def attribution():
    return FileResponse(ROOT / "ATTRIBUTION.md", media_type="text/plain; charset=utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="any Hugging Face causal LM that returns attention weights")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    state["model_id"] = args.model
    threading.Thread(target=get_llm, daemon=True).start()      # warm up while the page loads
    print(f"NeuroScape with live LLM tracing: http://127.0.0.1:{args.port}  (model: {args.model})")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
