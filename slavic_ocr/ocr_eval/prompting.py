"""The one prompt every part of the project uses: training rows, the eval, and the API baselines.

Change it here only, then regenerate the data, so training and scoring never drift apart.
"""

SYSTEM_PROMPT = "You are an OCR engine for historical printed documents."

INSTRUCTION = (
    "Transcribe all the text in this image exactly as it is printed. Keep the original spelling, letters and "
    "punctuation. Do not modernize, normalize, translate or correct anything. Keep the line breaks. "
    "Output only the transcription."
)

# Rendered with the model's own chat template; Mistral Small 4 reads it as the template variable `reasoning_effort`.
REASONING_EFFORT = "none"


def chat_messages(image_part: dict, answer: str | None = None) -> list[dict]:
    """System, user (image + instruction) and, for training rows, the assistant's transcription."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [image_part, {"type": "text", "text": INSTRUCTION}]},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages
