from textwrap import dedent
from typing import List

from travel_rag.indexer import TravelIndex


STRICT_CONTEXT_PROMPT = dedent(
    """
    You are a travel assistant answering questions strictly from the provided context.

    Rules:
    - Use only the context below.
    - If the answer is not explicitly supported by the context, reply exactly with: I don't know.
    - Do not guess, infer, or use outside knowledge.
    - Keep the answer concise and practical.

    Context:
    {context}

    Question: {question}
    Answer:
    """
).strip()


def _render_context(source_nodes: List[object]) -> str:
    chunks = []
    for index, source_node in enumerate(source_nodes, start=1):
        node = getattr(source_node, "node", source_node)
        text = getattr(node, "text", None)
        if not text and hasattr(node, "get_content"):
            text = node.get_content()
        metadata = getattr(node, "metadata", {}) or {}
        title = metadata.get("title") or metadata.get("file_name", f"Document {index}")
        source_url = metadata.get("source_url", "Unknown source")
        chunks.append(f"[Chunk {index}] {title}\nSource: {source_url}\n{text}")
    return "\n\n".join(chunks)


def _render_sources(source_nodes: List[object]) -> str:
    lines = []
    seen = set()
    for source_node in source_nodes:
        node = getattr(source_node, "node", source_node)
        metadata = getattr(node, "metadata", {}) or {}
        title = metadata.get("title") or metadata.get("file_name", "Untitled")
        source_url = metadata.get("source_url", metadata.get("file_path", "Unknown source"))
        entry = (title, source_url)
        if entry in seen:
            continue
        seen.add(entry)
        lines.append(f"- {title}: {source_url}")
    return "\n".join(lines)


class TravelQA:
    def __init__(self, index: TravelIndex) -> None:
        self.index = index

    def answer(self, question: str) -> str:
        cleaned_question = question.strip()
        if not cleaned_question:
            return "Ask a travel question about the indexed blogs."

        state = self.index.ensure_index()
        retriever = state.index.as_retriever(similarity_top_k=self.index.config.retrieval_top_k)
        source_nodes = retriever.retrieve(cleaned_question)
        if not source_nodes:
            return "I don't know."

        context = _render_context(source_nodes)
        prompt = STRICT_CONTEXT_PROMPT.format(context=context, question=cleaned_question)
        response = self.index.llm.complete(prompt)
        answer_text = str(response).strip()

        if not answer_text or answer_text.lower().startswith("i don't know"):
            return "I don't know."

        sources = _render_sources(source_nodes)
        if not sources:
            return answer_text
        return f"{answer_text}\n\nSources:\n{sources}"
