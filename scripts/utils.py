import json
import re

def extract_json(text):
    """
    Extracts the first valid JSON object or list inside an LLM output.
    Supports blocks with ```json fences.
    Returns None if nothing valid is found.
    """

    # match both fenced and unfenced JSON
    patterns = [
        r"```json\s*(\{.*?\}|\[.*?\])\s*```",
        r"```.*?\s*(\{.*?\}|\[.*?\])\s*```",
        r"(\{.*?\}|\[.*?\])",
    ]

    for pat in patterns:
        matches = re.findall(pat, text, flags=re.DOTALL)
        for m in matches:
            try:
                return json.loads(m)
            except Exception:
                pass

    return None
