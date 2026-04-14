from typing import AsyncGenerator
from openai import AsyncOpenAI
from agent.state import AgentState
from config import get_settings
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise research assistant. Your job is to answer questions using ONLY the search results provided.

Rules:
1. Base your answer strictly on the provided search results — do not use prior knowledge
2. Be concise but comprehensive
3. Cite sources inline using [1], [2], etc. notation matching the numbered source list
4. If the search results don't contain enough information, say so clearly
5. Structure your answer in clear paragraphs
6. Start directly with the answer — no preamble
"""


def _build_context(results: list[dict]) -> str:
    """Format reranked results into a numbered context block for the LLM."""
    lines = []
    for i, r in enumerate(results, 1):
        content = r.get("content", "").strip()
        if not content:
            continue                        # skip sources with empty content
        lines.append(f"[{i}] {r['title']}")
        lines.append(f"URL: {r['url']}")
        lines.append(f"Content: {content}")
        lines.append("")
    return "\n".join(lines)


def _build_messages(query: str, context: str) -> list[dict]:
    """Build the messages payload for the OpenAI API."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Question: {query}\n\nSearch Results:\n{context}"},
    ]


class AnswerNode:
    def __init__(self):
        settings = get_settings()
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model
        self._max_completion_tokens = settings.max_completion_tokens
        self._temperature = settings.temperature

    async def run(self, state: AgentState) -> AgentState:
        """Non-streaming: Synthesizes a full answer and writes to state.answer."""
        if state.has_error:
            return state

        context = _build_context(state.reranked_results)
        # Guard: if context is empty after filtering, set error explicitly
        if not context.strip():
            state.error = "No content available to generate an answer."
            return state

        messages = _build_messages(state.query, context)
        logger.debug("answer_node.run | query=%s | sources=%d | context_len=%d",
                     state.query, len(state.reranked_results), len(context))

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
            )
            state.answer = response.choices[0].message.content

        except Exception as e:
            logger.error("answer_node.run failed: %s", e)
            state.error = f"Answer generation failed: {str(e)}"

        return state

    async def stream(self, state: AgentState) -> AsyncGenerator[str, None]:
        """
        Streaming: Yields answer tokens one by one.
        Yields an error event string if something goes wrong
        so graph.py can forward it to the frontend.
        """
        if state.has_error:
            return

        context = _build_context(state.reranked_results)
        # Guard: empty context — yield a visible error token instead of silence
        if not context.strip():
            logger.warning("answer_node.stream | empty context, cannot generate answer")
            yield "__ERROR__: No relevant content found to generate an answer."
            return

        messages = _build_messages(state.query, context)
        logger.debug("answer_node.stream | query=%s | sources=%d | context_len=%d",
                     state.query, len(state.reranked_results), len(context))
        logger.info("answer_node.stream | context preview: %s", context[:300])
        try:
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                stream=True,
            )

            has_yielded = False
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    has_yielded = True
                    yield delta

            # Guard: stream finished but nothing came out
            if not has_yielded:
                logger.warning("answer_node.stream | stream completed with zero tokens")
                yield "No answer could be generated for this query."

        except Exception as e:
            logger.error("answer_node.stream failed: %s", e)
            yield f"__ERROR__: {str(e)}"


# Singleton instance
answer_node = AnswerNode()
