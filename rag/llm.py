# Integrates with the Google Gemini API to generate answers from retrieved document context.

import os
import google.generativeai as genai

_MODEL_NAME = "gemini-1.5-flash"
_model = None


def _get_model():
    """Configure and return the Gemini generative model, initializing once."""
    global _model
    if _model is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set. "
                "Copy .env.example to .env and add your key."
            )
        genai.configure(api_key=api_key)
        _model = genai.GenerativeModel(_MODEL_NAME)
    return _model


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    """Construct the RAG prompt from the question and retrieved chunks.

    Args:
        question: The user's question.
        context_chunks: List of chunk dicts from the vector store query.

    Returns:
        A formatted prompt string ready to be sent to the LLM.
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(f"[{i}] (Source: {chunk['source']})\n{chunk['text']}")

    context_text = "\n\n".join(context_parts)

    return (
        "You are a helpful assistant. Answer the question below using only the provided context.\n"
        "If the answer is not found in the context, say so clearly.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """Generate an answer to the question using retrieved document chunks.

    Args:
        question: The user's natural language question.
        context_chunks: Relevant chunks retrieved from the vector store.

    Returns:
        The model's answer as a plain string.
    """
    model = _get_model()
    prompt = build_prompt(question, context_chunks)
    response = model.generate_content(prompt)
    return response.text.strip()
