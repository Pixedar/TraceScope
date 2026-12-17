"""
Optional explicit preprocessing before embedding (off by default).

Embedding models can place "That explains why he changed his decision" and
"That doesn't explain why he changed his decision" close together, and they
cannot see what "that" or "he" refers to. This provider asks an LLM to restate
each text so that references (resolved only from the preceding step),
negations, who does what to whom and changes of mind are explicit, then embeds
the original text followed by the restatement:

    <original text>

    Explicit reading: <restatement>

The original wording is always kept, and the session's texts are never
replaced. Restatements are cached, and model_name() carries a tag for these
settings, so stored embeddings and result caches never mix raw and explicit
vectors. Pass the same provider to TraceQuery so query texts are treated the
same way (they are restated without context). If a restatement fails, that
text is embedded as it is and a warning is logged.

Enable it with TraceScopeConfig(embedding_preprocessing="explicit"), or wrap a
provider yourself:

    from tracescope.providers.explicit import ExplicitContextEmbedding
    pipeline.embedding_provider = ExplicitContextEmbedding(
        pipeline.embedding_provider, pipeline.llm_provider)

An LLM rewrite can add distortions of its own, so raw embedding stays the
default. examples/explicit_preprocessing_benchmark.py measures the difference.
"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence

import numpy as np

from tracescope.providers.embedding import EmbeddingProvider
from tracescope.providers.llm import LLMProvider

logger = logging.getLogger(__name__)

PROMPT_VERSION = "explicit-v1"
_MAX_FAILURES_IN_ROW = 5  # then stop calling the LLM for the rest of the batch

SYSTEM_PROMPT = """You restate a single text so that its meaning is explicit for a text-embedding model.

Rules:
- Keep the meaning exactly. Do not add facts, guesses, opinions or details that the text and its context do not state.
- Replace references such as "he", "it", "this" or "that" with what they refer to, but only when the context states it. Otherwise keep them as they are.
- Use the context only to resolve references in the text; do not summarise the context.
- State negation explicitly, for example "X is NOT the case".
- State who does what to whom when the text describes an action.
- If the text changes, reverses or confirms an earlier belief or decision, say so.
- Be concise. Reply with the restatement only."""


class ExplicitContextEmbedding(EmbeddingProvider):
    """Embeds each text together with an explicit LLM restatement of it.

    Args:
        base: The embedding provider that embeds the final strings.
        llm: The LLM provider that writes the restatements.
        cache: Optional LLMResponseCache for the restatements.
        context_steps: How many preceding steps of the same path are given as
            context when a whole session is embedded (0 = no context).
        include_original: Embed "original + restatement" (default) or the
            restatement alone.
        max_workers: Parallel LLM requests for uncached restatements.
    """

    def __init__(
        self,
        base: EmbeddingProvider,
        llm: LLMProvider,
        cache=None,
        context_steps: int = 1,
        include_original: bool = True,
        max_workers: int = 8,
    ):
        self._base = base
        self._llm = llm
        self._cache = cache
        self._context_steps = max(0, int(context_steps))
        self._include_original = bool(include_original)
        self._max_workers = max(1, int(max_workers))
        settings = (f"{PROMPT_VERSION}|{llm.model_name()}|ctx={self._context_steps}"
                    f"|orig={int(self._include_original)}")
        self._tag = hashlib.sha256(settings.encode("utf-8")).hexdigest()[:6]
        self.fallbacks = 0  # texts embedded raw because their restatement failed
        self._failures_in_row = 0

    def model_name(self) -> str:
        return f"{self._base.model_name()}+explicit-{self._tag}"

    # ── Restatement ──────────────────────────────────────────────────

    @staticmethod
    def _user_prompt(text: str, context: Optional[str]) -> str:
        ctx = context.strip() if context and context.strip() else "(none)"
        return f"Context (preceding text):\n{ctx}\n\nText to restate:\n{text}"

    def _restate(self, user_prompt: str) -> Optional[str]:
        if self._failures_in_row >= _MAX_FAILURES_IN_ROW:
            return None
        try:
            out = (self._llm.complete(SYSTEM_PROMPT, user_prompt) or "").strip()
        except Exception as e:
            self._failures_in_row += 1
            logger.warning("Explicit restatement failed: %s", e)
            return None
        self._failures_in_row = 0
        return out or None

    def prepare(self, texts: Sequence[str], contexts: Optional[Sequence[Optional[str]]] = None) -> List[str]:
        """Return the strings that are embedded: each original text plus its restatement."""
        texts = list(texts)
        if contexts is None or self._context_steps == 0:
            contexts = [None] * len(texts)
        if len(contexts) != len(texts):
            raise ValueError("contexts must have one entry per text")
        prompts = [self._user_prompt(t, c) for t, c in zip(texts, contexts)]
        llm_name = self._llm.model_name()

        restated: List[Optional[str]] = [None] * len(prompts)
        missing = {}
        for i, p in enumerate(prompts):
            hit = self._cache.get(llm_name, SYSTEM_PROMPT, p) if self._cache is not None else None
            if hit:
                restated[i] = hit
            else:
                missing.setdefault(p, []).append(i)
        if missing:
            self._failures_in_row = 0
            unique = list(missing)
            with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                outs = list(pool.map(self._restate, unique))
            for p, out in zip(unique, outs):
                if out is None:
                    continue
                if self._cache is not None:
                    self._cache.put(llm_name, SYSTEM_PROMPT, p, out)
                for i in missing[p]:
                    restated[i] = out

        failed = sum(r is None for r in restated)
        if failed:
            self.fallbacks += failed
            logger.warning("Explicit preprocessing: %d of %d texts embedded without a restatement",
                           failed, len(texts))
        return [self._combine(t, r) for t, r in zip(texts, restated)]

    def _combine(self, text: str, restatement: Optional[str]) -> str:
        if not restatement:
            return text
        if not self._include_original:
            return restatement
        return f"{text}\n\nExplicit reading: {restatement}"

    def session_contexts(self, session) -> List[Optional[str]]:
        """The preceding step(s) of each entry's own path, or None for a first step."""
        by_step = {(e.path_id, e.step_index): e.text for e in session.entries}
        contexts = []
        for e in session.entries:
            prev = [by_step.get((e.path_id, e.step_index - j)) for j in range(self._context_steps, 0, -1)]
            prev = [p for p in prev if p]
            contexts.append("\n".join(prev) if prev else None)
        return contexts

    # ── EmbeddingProvider interface ──────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        return self._base.embed(self.prepare([text])[0])

    def embed_batch(self, texts: List[str], batch_size: int = 100,
                    contexts: Optional[Sequence[Optional[str]]] = None) -> np.ndarray:
        return self._base.embed_batch(self.prepare(texts, contexts), batch_size=batch_size)

    def embed_session(self, session) -> np.ndarray:
        """Embed a TraceSession, giving each entry the preceding step of its path as context."""
        return self.embed_batch(session.texts, contexts=self.session_contexts(session))
