"""RAG QA chain using a local Ollama LLM (plus a Groq-backed variant for the public demo API)."""

import os
from typing import List, Tuple

import requests

_DEFAULT_MODEL = "llama3.2"
_OLLAMA_URL = "http://localhost:11434/api/generate"

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODEL = "llama-3.1-8b-instant"

_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly based on "
    "the provided context excerpts from a document. "
    "If the answer is not in the context, say you don't know. "
    "Be concise and accurate."
)


def _build_prompt(question: str, context_chunks: List[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def ask_ollama(
    question: str,
    context_chunks: List[str],
    model: str = _DEFAULT_MODEL,
    ollama_url: str = _OLLAMA_URL,
) -> str:
    """Send the question + retrieved context to Ollama and return the answer."""
    prompt = _build_prompt(question, context_chunks)
    payload = {
        "model": model,
        "prompt": prompt,
        "system": _SYSTEM_PROMPT,
        "stream": False,
    }
    try:
        response = requests.post(ollama_url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return (
            "Could not connect to Ollama. "
            "Make sure Ollama is running (`ollama serve`) and the model is pulled "
            f"(`ollama pull {model}`)."
        )
    except requests.exceptions.Timeout:
        return "Ollama request timed out. The model may be loading — try again."
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return (
                f"Model '{model}' not found in Ollama. "
                f"Pull it first with:  ollama pull {model}"
            )
        return f"Ollama returned an error: {exc}"


def rag_answer(
    question: str,
    context_results: List[Tuple[str, float]],
    model: str = _DEFAULT_MODEL,
    ollama_url: str = _OLLAMA_URL,
) -> Tuple[str, List[str]]:
    """
    Given retrieved (chunk, score) pairs, ask the LLM and return
    (answer, source_chunks).
    """
    chunks = [chunk for chunk, _ in context_results]
    answer = ask_ollama(question, chunks, model=model, ollama_url=ollama_url)
    return answer, chunks


def ask_groq(question: str, context_chunks: List[str], model: str = _GROQ_MODEL) -> str:
    """Send the question + retrieved context to Groq's hosted Llama and return the answer."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return "Demo server is misconfigured (missing GROQ_API_KEY)."

    prompt = _build_prompt(question, context_chunks)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = requests.post(_GROQ_URL, json=payload, headers=headers, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout:
        return "The model request timed out — please try again."
    except requests.exceptions.HTTPError as exc:
        return f"Groq returned an error: {exc}"
    except (KeyError, IndexError, ValueError):
        return "Received an unexpected response from the model."


def rag_answer_groq(
    question: str,
    context_results: List[Tuple[str, float]],
    model: str = _GROQ_MODEL,
) -> Tuple[str, List[str]]:
    """Groq-backed variant of rag_answer, used by the public demo API."""
    chunks = [chunk for chunk, _ in context_results]
    answer = ask_groq(question, chunks, model=model)
    return answer, chunks


_PODCAST_SYSTEM = (
    "You are a podcast script writer. Write engaging, conversational dialogue."
)

_PODCAST_PROMPT_TMPL = """\
Based on the document excerpts below, write a short podcast dialogue (8–10 exchanges) \
between two hosts named Alex and Sam who discuss the key ideas in an engaging way.

Document excerpts:
{context}

Rules:
- Output ONLY the dialogue, nothing else.
- Each line must start with "Alex:" or "Sam:" followed by their words.
- Alternate speakers. Start with Alex.
- Do not add stage directions, headings, or commentary.
"""


def generate_podcast_script(
    chunks: List[str],
    model: str = _DEFAULT_MODEL,
    ollama_url: str = _OLLAMA_URL,
    max_context_chunks: int = 10,
) -> List[Tuple[str, str]]:
    """Ask the LLM to produce a two-host podcast dialogue about the document.

    Returns a list of ``(speaker_label, text)`` pairs, e.g.
    ``[("Alex", "Welcome to the show…"), ("Sam", "Thanks, Alex…"), …]``.
    Returns an empty list if the LLM call fails.
    """
    context = "\n\n---\n\n".join(chunks[:max_context_chunks])
    prompt = _PODCAST_PROMPT_TMPL.format(context=context)
    payload = {
        "model": model,
        "prompt": prompt,
        "system": _PODCAST_SYSTEM,
        "stream": False,
    }
    try:
        response = requests.post(ollama_url, json=payload, timeout=180)
        response.raise_for_status()
        raw = response.json().get("response", "").strip()
    except Exception:
        return []

    lines: List[Tuple[str, str]] = []
    for line in raw.splitlines():
        line = line.strip()
        if ":" in line:
            speaker, _, text = line.partition(":")
            speaker = speaker.strip()
            text = text.strip()
            if speaker in {"Alex", "Sam"} and text:
                lines.append((speaker, text))
    return lines

