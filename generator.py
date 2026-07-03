"""
generator.py
------------
Generates a cited "Related Work" paragraph from retrieved chunks using
google/flan-t5-base, run entirely locally via transformers. No API keys,
no external calls.

Strategy: flan-t5-base is a small instruction-tuned model, not a strong
long-form writer, so instead of asking it to freely narrate several
sources at once (which tends to drop citations or hallucinate), we
generate one grounded sentence PER retrieved source, then stitch the
sentences into a paragraph with bracketed citation tags. This keeps
every generated claim traceable to a specific chunk.
"""

from typing import List, Dict, Any, Optional

from transformers import pipeline

MODEL_NAME = "google/flan-t5-base" # Original model for lower resource usage. Consider flan-t5-large/xl if you have a powerful GPU.

_generator = None


def _get_generator():
    global _generator
    if _generator is None:
        _generator = pipeline("text-generation", model=MODEL_NAME)
    return _generator


def _summarize_chunk(query: str, chunk_text: str, source: str) -> str:
    """Ask flan-t5-base to compress one chunk into a single sentence relevant to the query."""
    prompt = (
        f"Summarize in one sentence how this text relates to the research topic.\n"
        f"Topic: {query}\n"
        f"Text: {chunk_text}\n"
        f"One-sentence summary:"
    )
    gen = _get_generator()
    output = gen(prompt, max_new_tokens=60, do_sample=False)[0]["generated_text"].strip()
    if not output:
        # Fallback: trim the raw chunk if generation returns nothing usable
        output = chunk_text[:200].rsplit(" ", 1)[0] + "..."
    return output


def generate_related_work(query: str, retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    retrieved: list of chunk metadata dicts from VectorStore.search(), each with
               "text", "source", "page", "score".

    Returns:
        {
          "text": "<related work paragraph with [Source Title] citations>",
          "sources": [{"index": 1, "source": ..., "excerpt": ...}, ...]
        }
    """
    if not retrieved:
        return {
            "text": "No relevant chunks were retrieved. Try ingesting more papers "
                    "or rephrasing the research topic.",
            "sources": [],
        }

    # Group chunks by source so each paper is discussed once, using its
    # single highest-scoring chunk (keeps the paragraph concise).
    best_per_source: Dict[str, Dict[str, Any]] = {}
    for chunk in retrieved:
        src = chunk["source"]
        if src not in best_per_source or chunk["score"] > best_per_source[src]["score"]:
            best_per_source[src] = chunk

    ordered = sorted(best_per_source.values(), key=lambda c: -c["score"])

    sentences = []
    sources_out = []
    for i, chunk in enumerate(ordered, start=1):
        summary = _summarize_chunk(query, chunk["text"], chunk["source"])
        if i == 1:
            lead = f"Research in this area builds on several foundational contributions. {chunk['source']} established core concepts relevant to this direction: {summary} [{chunk['source']}]"
            sentences.append(lead)
        else:
            sentences.append(
                f"Building on this, {chunk['source']} further contributed to the field: {summary} [{chunk['source']}]"
            )
        sources_out.append({
            "index": i,
            "source": chunk["source"],
            "page": chunk.get("page"),
            "excerpt": chunk["text"][:220].rsplit(" ", 1)[0] + "...",
        })

    paragraph = "\n\n".join(sentences)
    return {"text": paragraph, "sources": sources_out}
