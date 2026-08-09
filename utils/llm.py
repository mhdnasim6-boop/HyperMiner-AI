"""Local LLM integration (Ollama) for geological interpretation of SAM results.

The LLM never performs mineral identification - that has already been done
by the Spectral Angle Mapper (SAM) algorithm elsewhere in the app. This
module only turns an already-computed SAM result into a short, plain-
language geological interpretation. All LLM-related code lives here; it
has no Streamlit dependency.
"""

import json
import urllib.error
import urllib.request

# Change this one variable to use a different local Ollama model.
DEFAULT_MODEL = "qwen2.5:3b"

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
REQUEST_TIMEOUT_SECONDS = 120

UNAVAILABLE_MESSAGE = (
    "Unable to connect to the local LLM.\n"
    "Please start Ollama and ensure the selected model is available."
)

SYSTEM_PROMPT = (
    "You are a hyperspectral remote sensing assistant. Mineral "
    "identification has already been completed by the Spectral Angle "
    "Mapper (SAM) algorithm - you must not perform mineral identification "
    "yourself, invent minerals, or contradict the SAM result. Only use "
    "the SAM results supplied to you. Explain what the best match means "
    "geologically, and mention if other candidate minerals scored "
    "similarly. Keep your answer concise (maximum 150 words), "
    "professional, and easy for a non-specialist to understand."
)


class OllamaUnavailableError(Exception):
    """Raised when the local Ollama server can't be reached or fails."""


def _build_user_prompt(report_data: dict) -> str:
    """Render the structured SAM result into a plain-text prompt body."""
    pixel = report_data.get("pixel", {})
    best_match = report_data.get("best_match", {})
    top_matches = report_data.get("top_matches", [])

    lines = [
        f"Dataset: {report_data.get('dataset', 'unknown dataset')}",
        f"Sensor: {report_data.get('sensor', 'unknown sensor')}",
        f"Pixel location: (x={pixel.get('x')}, y={pixel.get('y')})",
        "",
        "Best SAM match:",
        f"- Mineral: {best_match.get('mineral')}",
        f"- Similarity: {best_match.get('similarity'):.1f}%",
        f"- SAM angle: {best_match.get('sam_angle'):.3f} radians",
        "",
        "Top matches (mineral - similarity %):",
    ]
    for match in top_matches:
        lines.append(f"- {match.get('mineral')}: {match.get('similarity'):.1f}%")

    lines.append("")
    lines.append("Provide a brief geological interpretation of these SAM results.")

    return "\n".join(lines)


def generate_geology_report(report_data: dict, model: str = DEFAULT_MODEL) -> str:
    """Generate a plain-text geological interpretation of a SAM result.

    Sends the already-computed SAM output to a local Ollama model and asks
    it to interpret (not re-derive) the result. Never triggers any SAM
    computation itself.

    Args:
        report_data: Structured SAM output, e.g.:
            {
                "dataset": "...",
                "pixel": {"x": ..., "y": ...},
                "best_match": {
                    "mineral": ..., "similarity": ..., "sam_angle": ...
                },
                "top_matches": [{"mineral": ..., "similarity": ...}, ...],
                "sensor": "AVIRIS",
            }
        model: Ollama model name to use.

    Returns:
        The model's plain-text response.

    Raises:
        OllamaUnavailableError: If Ollama can't be reached, times out, or
            returns an unusable response.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(report_data)},
        ],
        "stream": False,
    }

    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        # OSError covers urllib.error.URLError/HTTPError (connection
        # refused, timeout, model-not-found HTTP errors, etc.) - all of
        # them mean "the local LLM isn't usable right now."
        raise OllamaUnavailableError(UNAVAILABLE_MESSAGE) from exc

    content = body.get("message", {}).get("content")
    if not content:
        raise OllamaUnavailableError(UNAVAILABLE_MESSAGE)

    return content.strip()
