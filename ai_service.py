"""
ai_service.py — OmniMind Hub Intelligent Processing Engine
Handles all AI provider integrations: structured content analysis and vector embeddings.
"""

import logging
import os
from typing import List

from openai import OpenAI, APIError, RateLimitError, APITimeoutError
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AI Client Initialisation
# ---------------------------------------------------------------------------
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Lazily initialise and return the shared OpenAI client."""
    global _client
    if _client is None:
        api_key = os.environ.get("AI_API_KEY")
        if not api_key:
            raise EnvironmentError("AI_API_KEY environment variable is not set.")
        _client = OpenAI(api_key=api_key,base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        logger.info("OpenAI client redirected to Google Gemini API successfully.")
    return _client


# ---------------------------------------------------------------------------
# Pydantic Schema — Structured Output Contract
# ---------------------------------------------------------------------------
class MaterialMetadata(BaseModel):
    """Rigid validation schema returned by the AI content-analysis pipeline."""

    category: str = Field(
        ...,
        description=(
            "A high-level academic or professional category "
            "(e.g., Computer Science, Mathematics, Finance, Biology)."
        ),
    )
    tags: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3–5 specific conceptual or technical sub-topic keywords.",
    )
    summary: str = Field(
        ...,
        description=(
            "A precise, high-density 2-sentence summary of the text content. "
            "No filler. Dense information only."
        ),
    )


# ---------------------------------------------------------------------------
# Fallback Constants
# ---------------------------------------------------------------------------
_FALLBACK_METADATA = MaterialMetadata(
    category="Uncategorized",
    tags=["general", "untagged", "review-needed"],
    summary=(
        "Automatic analysis was unavailable for this document. "
        "Please review and categorise manually."
    ),
)

_EMBEDDING_MODEL = "text-embedding-004"
_EMBEDDING_DIMENSIONS = 768
_ANALYSIS_MODEL = "gemini-2.5-flash"  # Supports structured outputs / .parse()


# ---------------------------------------------------------------------------
# Public Interface
# ---------------------------------------------------------------------------
def analyze_content(title: str, content: str) -> MaterialMetadata:
    """
    Use the AI provider's Structured Outputs engine to classify, tag, and
    summarise the supplied document.

    Falls back to `_FALLBACK_METADATA` on any AI-side failure so that the
    caller can always persist user data.

    Args:
        title:   The document title.
        content: The full document body.

    Returns:
        A validated `MaterialMetadata` instance.
    """
    prompt = (
        f"Analyse the following document and return structured metadata.\n\n"
        f"Title: {title}\n\n"
        f"Content:\n{content[:6000]}"  # Guard against very large payloads
    )

    try:
        client = _get_client()
        logger.info("Requesting structured content analysis for: '%s'", title)

        completion = client.beta.chat.completions.parse(
            model=_ANALYSIS_MODEL,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a meticulous knowledge-management assistant. "
                        "Analyse the user-supplied document and return a "
                        "structured JSON response that strictly conforms to the "
                        "MaterialMetadata schema. Be concise and precise."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            response_format=MaterialMetadata,
        )

        result: MaterialMetadata = completion.choices[0].message.parsed
        logger.info(
            "Content analysis complete — category='%s', tags=%s",
            result.category,
            result.tags,
        )
        return result

    except RateLimitError:
        logger.warning(
            "OpenAI rate limit reached during analysis of '%s'. Using fallback.", title
        )
    except APITimeoutError:
        logger.warning(
            "OpenAI request timed out during analysis of '%s'. Using fallback.", title
        )
    except APIError as exc:
        logger.error(
            "OpenAI API error during analysis of '%s': %s. Using fallback.", title, exc
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Unexpected error during analysis of '%s': %s. Using fallback.", title, exc
        )

    return _FALLBACK_METADATA


def generate_embedding(text: str) -> List[float]:
    """
    Convert an arbitrary text string into a 1536-dimensional embedding vector
    using OpenAI's text-embedding-3-small model.

    Falls back to a zero-vector on failure so that callers receive a usable
    (though semantically empty) representation rather than an exception.

    Args:
        text: The text to embed (document body or search query).

    Returns:
        A list of 1536 floats representing the embedding.
    """
    if not text or not text.strip():
        logger.warning("generate_embedding received empty text; returning zero-vector.")
        return [0.0] * _EMBEDDING_DIMENSIONS

    # Embedding models have a token limit; truncate conservatively.
    truncated = text[:8000]

    try:
        client = _get_client()
        logger.debug("Generating embedding for text snippet: '%.80s…'", truncated)

        response = client.embeddings.create(
            model=_EMBEDDING_MODEL,
            input=truncated,
        )
        vector = response.data[0].embedding

        if len(vector) != _EMBEDDING_DIMENSIONS:
            logger.warning(
                "Embedding dimension mismatch: expected %d, got %d.",
                _EMBEDDING_DIMENSIONS,
                len(vector),
            )

        logger.debug("Embedding generated successfully (%d dims).", len(vector))
        return vector

    except RateLimitError:
        logger.warning("OpenAI rate limit reached during embedding generation.")
    except APITimeoutError:
        logger.warning("OpenAI request timed out during embedding generation.")
    except APIError as exc:
        logger.error("OpenAI API error during embedding generation: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error during embedding generation: %s", exc)

    logger.warning("Returning zero-vector fallback for embedding.")
    return [0.0] * _EMBEDDING_DIMENSIONS
