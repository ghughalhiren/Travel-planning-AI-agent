from typing import Dict, List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from travel_rag.config import AppConfig, DEFAULT_CONFIG
from travel_rag.crawler import crawl_urls, parse_urls
from travel_rag.indexer import TravelIndex
from travel_rag.qa import TravelQA


class ChatRequest(BaseModel):
    message: str


class CrawlRequest(BaseModel):
    urls: str


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Travel RAG</title>
    <style>
      :root {
        --bg: #f3efe5;
        --panel: rgba(255, 252, 246, 0.82);
        --text: #10231d;
        --muted: #4c665a;
        --accent: #0b7a5a;
        --accent-2: #d26f37;
        --border: rgba(16, 35, 29, 0.12);
        --shadow: 0 18px 45px rgba(39, 52, 46, 0.12);
      }

      * { box-sizing: border-box; }
      body {
        margin: 0;
        min-height: 100vh;
        font-family: Georgia, "Times New Roman", serif;
        color: var(--text);
        background:
          radial-gradient(circle at top left, rgba(210, 111, 55, 0.18), transparent 22%),
          radial-gradient(circle at bottom right, rgba(11, 122, 90, 0.18), transparent 28%),
          linear-gradient(135deg, #f5f0e8 0%, #f2f4ef 100%);
      }

      .shell {
        width: min(1120px, calc(100% - 32px));
        margin: 24px auto 40px;
        display: grid;
        grid-template-columns: 340px 1fr;
        gap: 18px;
      }

      .panel {
        background: var(--panel);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border);
        border-radius: 24px;
        box-shadow: var(--shadow);
      }

      .sidebar {
        padding: 22px;
        position: sticky;
        top: 24px;
        align-self: start;
      }

      .app {
        padding: 22px;
      }

      h1, h2 {
        margin: 0 0 12px;
        font-weight: 700;
        letter-spacing: -0.03em;
      }

      h1 {
        font-size: clamp(2rem, 4vw, 3.4rem);
        line-height: 0.95;
      }

      h2 {
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--muted);
      }

      p {
        margin: 0 0 16px;
        color: var(--muted);
        line-height: 1.6;
      }

      .status {
        display: grid;
        gap: 12px;
        margin: 18px 0 24px;
      }

      .status-card {
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 14px 16px;
        background: rgba(255, 255, 255, 0.55);
      }

      .status-card strong {
        display: block;
        font-size: 1.35rem;
        margin-bottom: 4px;
      }

      .muted {
        color: var(--muted);
        font-size: 0.92rem;
      }

      textarea, input {
        width: 100%;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 14px 16px;
        font: inherit;
        color: var(--text);
        background: rgba(255, 255, 255, 0.88);
      }

      textarea {
        min-height: 140px;
        resize: vertical;
      }

      .row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
      }

      button {
        border: 0;
        border-radius: 999px;
        padding: 12px 18px;
        font: inherit;
        font-weight: 700;
        cursor: pointer;
        transition: transform 120ms ease, opacity 120ms ease;
      }

      button:hover { transform: translateY(-1px); }
      button:disabled { opacity: 0.65; cursor: wait; transform: none; }

      .primary {
        color: white;
        background: linear-gradient(135deg, var(--accent) 0%, #095640 100%);
      }

      .secondary {
        color: var(--text);
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid var(--border);
      }

      .chat-shell {
        display: grid;
        gap: 14px;
      }

      .chat-log {
        min-height: 480px;
        max-height: 66vh;
        overflow: auto;
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 18px;
        background:
          linear-gradient(180deg, rgba(255, 255, 255, 0.78), rgba(248, 246, 241, 0.94)),
          repeating-linear-gradient(
            180deg,
            transparent 0,
            transparent 28px,
            rgba(16, 35, 29, 0.025) 28px,
            rgba(16, 35, 29, 0.025) 29px
          );
      }

      .bubble {
        margin-bottom: 14px;
        padding: 14px 16px;
        border-radius: 18px;
        max-width: 88%;
        white-space: pre-wrap;
        line-height: 1.6;
      }

      .user {
        margin-left: auto;
        background: linear-gradient(135deg, rgba(11, 122, 90, 0.95), rgba(13, 91, 69, 0.96));
        color: white;
      }

      .assistant {
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(16, 35, 29, 0.09);
      }

      .section {
        margin-bottom: 24px;
      }

      .message {
        margin-top: 12px;
        padding: 12px 14px;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.75);
        border: 1px solid var(--border);
        white-space: pre-wrap;
      }

      @media (max-width: 900px) {
        .shell {
          grid-template-columns: 1fr;
        }
        .sidebar {
          position: static;
        }
      }
    </style>
  </head>
  <body>
    <main class="shell">
      <aside class="panel sidebar">
        <p class="muted">Offline travel retrieval prototype</p>
        <h1>Travel RAG</h1>
        <p>Ask questions against your crawled travel blogs. Answers are restricted to retrieved context. If the context does not support the answer, the app returns <strong>I don't know.</strong></p>

        <section class="section">
          <h2>Index Status</h2>
          <div class="status" id="status-grid"></div>
        </section>

        <section class="section">
          <h2>Crawl Blogs</h2>
          <p>Paste one URL per line, then crawl and rebuild the index.</p>
          <textarea id="crawl-urls" placeholder="https://example.com/kyoto-guide&#10;https://example.com/rome-itinerary"></textarea>
          <div class="row" style="margin-top: 12px;">
            <button class="primary" id="crawl-button">Crawl and Reindex</button>
            <button class="secondary" id="refresh-button">Rebuild from docs</button>
          </div>
          <div class="message muted" id="crawl-result">No crawl has run in this browser session yet.</div>
        </section>
      </aside>

      <section class="panel app">
        <div class="chat-shell">
          <div>
            <h2>Ask the Corpus</h2>
            <p>Try questions like “What did the blogs say about the best time to visit Kyoto?”</p>
          </div>

          <div id="chat-log" class="chat-log"></div>

          <div class="row">
            <input id="chat-input" type="text" placeholder="Ask a travel question..." />
            <button class="primary" id="send-button">Send</button>
          </div>
        </div>
      </section>
    </main>

    <script>
      const statusGrid = document.getElementById("status-grid");
      const crawlResult = document.getElementById("crawl-result");
      const chatLog = document.getElementById("chat-log");
      const chatInput = document.getElementById("chat-input");
      const sendButton = document.getElementById("send-button");
      const crawlButton = document.getElementById("crawl-button");
      const refreshButton = document.getElementById("refresh-button");

      function addBubble(text, role) {
        const bubble = document.createElement("div");
        bubble.className = `bubble ${role}`;
        bubble.textContent = text;
        chatLog.appendChild(bubble);
        chatLog.scrollTop = chatLog.scrollHeight;
      }

      function renderStatus(status) {
        const cards = [
          ["Docs", status.doc_count],
          ["Chunks", status.chunk_count],
          ["Embeddings", status.embedding_model],
          ["Ollama", status.ollama_model],
        ];
        statusGrid.innerHTML = "";
        for (const [label, value] of cards) {
          const card = document.createElement("div");
          card.className = "status-card";
          const strong = document.createElement("strong");
          strong.textContent = value;
          const muted = document.createElement("div");
          muted.className = "muted";
          muted.textContent = label;
          card.appendChild(strong);
          card.appendChild(muted);
          statusGrid.appendChild(card);
        }
      }

      async function loadStatus() {
        const response = await fetch("/api/status");
        if (!response.ok) {
          throw new Error(`Status request failed: ${response.status}`);
        }
        const status = await response.json();
        renderStatus(status);
      }

      async function sendChat() {
        const message = chatInput.value.trim();
        if (!message) return;
        chatInput.value = "";
        addBubble(message, "user");
        sendButton.disabled = true;
        try {
          const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message }),
          });
          const payload = await response.json();
          if (!response.ok) {
            throw new Error(payload.detail || "Chat request failed.");
          }
          addBubble(payload.answer, "assistant");
          await loadStatus();
        } catch (error) {
          addBubble(`Error: ${error.message || error}`, "assistant");
        } finally {
          sendButton.disabled = false;
        }
      }

      async function crawlDocs() {
        crawlButton.disabled = true;
        try {
          const response = await fetch("/api/crawl", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ urls: document.getElementById("crawl-urls").value }),
          });
          const payload = await response.json();
          if (!response.ok) {
            throw new Error(payload.detail || payload.message || "Crawl failed.");
          }
          crawlResult.textContent = payload.message;
          await loadStatus();
        } catch (error) {
          crawlResult.textContent = `Error: ${error.message || error}`;
        } finally {
          crawlButton.disabled = false;
        }
      }

      async function rebuildDocs() {
        refreshButton.disabled = true;
        try {
          const response = await fetch("/api/reindex", { method: "POST" });
          const payload = await response.json();
          if (!response.ok) {
            throw new Error(payload.detail || payload.message || "Reindex failed.");
          }
          crawlResult.textContent = payload.message;
          await loadStatus();
        } catch (error) {
          crawlResult.textContent = `Error: ${error.message || error}`;
        } finally {
          refreshButton.disabled = false;
        }
      }

      sendButton.addEventListener("click", sendChat);
      chatInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          sendChat();
        }
      });
      crawlButton.addEventListener("click", crawlDocs);
      refreshButton.addEventListener("click", rebuildDocs);

      addBubble("Ask a question after you have crawled some travel blogs.", "assistant");
      loadStatus();
    </script>
  </body>
</html>
"""


def _json_status(index: TravelIndex) -> Dict[str, object]:
    return index.get_status()


def _serialize_crawl_results(results: List[object]) -> str:
    if not results:
        return "No URLs were crawled."
    lines = [f"Crawled {len(results)} URL(s):"]
    for result in results:
        lines.append(f"- {result.title}: {result.path.name}")
    return "\n".join(lines)


def create_app(config: AppConfig = DEFAULT_CONFIG) -> FastAPI:
    index = TravelIndex(config)
    qa = TravelQA(index)
    app = FastAPI(title="Travel RAG")

    @app.get("/", response_class=HTMLResponse)
    async def home() -> str:
        return HTML_TEMPLATE

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse(_json_status(index))

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> JSONResponse:
        try:
            answer = qa.answer(request.message)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse({"answer": answer})

    @app.post("/api/crawl")
    async def crawl(request: CrawlRequest) -> JSONResponse:
        urls = parse_urls(request.urls)
        if not urls:
            return JSONResponse({"message": "Add one URL per line, then try again."}, status_code=400)
        try:
            results = await crawl_urls(urls, config.docs_dir)
            index.ensure_index(force_rebuild=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse({"message": _serialize_crawl_results(results)})

    @app.post("/api/reindex")
    async def reindex() -> JSONResponse:
        try:
            index.ensure_index(force_rebuild=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse({"message": "Index refreshed from the current markdown files in docs/."})

    return app


def launch_app(host: str = DEFAULT_CONFIG.host, port: int = DEFAULT_CONFIG.port) -> None:
    app = create_app(DEFAULT_CONFIG)
    uvicorn.run(app, host=host, port=port)
