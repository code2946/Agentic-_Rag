"""Gradio chat UI. Talks to the local FastAPI service."""

from __future__ import annotations

import gradio as gr
import httpx

from agentic_rag.config import get_settings

API_URL = "http://localhost:8000/api/v1/ask"


def _ask(question: str, _history: list) -> str:
    if not question.strip():
        return ""
    try:
        r = httpx.post(API_URL, json={"q": question}, timeout=120.0)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPError as exc:
        return f"Request failed: {exc}"
    answer = data.get("answer", "(no answer)")
    citations = data.get("citations", [])
    if citations:
        lines = ["", "---", "**Citations**"]
        for c in citations:
            lines.append(f"- `{c['arxiv_id']}` — {c.get('title','')}")
        answer = f"{answer}\n" + "\n".join(lines)
    return answer


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Agentic RAG — arXiv assistant") as demo:
        gr.Markdown(
            "# Agentic RAG — arXiv assistant\n"
            "Ask a research question. The agent does hybrid retrieval, grades the "
            "passages, optionally rewrites the query, then answers with citations."
        )
        gr.ChatInterface(fn=_ask, type="messages")
    return demo


def main() -> None:
    settings = get_settings()
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=settings.gradio_port, show_api=False)


if __name__ == "__main__":
    main()
