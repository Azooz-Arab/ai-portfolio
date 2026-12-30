"""LLM integration (GPT-4o or Gemini) for plate reading and failure explanation."""
import base64
import json
import os
import re

import cv2

READ_PROMPT = (
    "Recognize the Saudi license plate number (digits and letters) in this image. "
    "Give the English (Latin) letters and Western digits (0-9) printed on the plate, not the Arabic script. "
    'Reply with JSON only: {"plate": "<digits and letters, no spaces>", "confidence": <0-1>}. '
    'If you cannot read it, use {"plate": "", "confidence": 0}.'
)

EXPLAIN_PROMPT = (
    "Explain what visual artifacts or degradations make this plate difficult for a standard "
    "vision system to read. Be specific (blur, glare, occlusion, tilt, low resolution, dirt...). "
    "Answer in 2-3 sentences."
)


def img_to_b64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode()


# Arabic-Indic digits (U+0660..U+0669) -> Western digits, so scoring compares like with like.
_AR_DIGITS = {0x0660 + i: ord("0") + i for i in range(10)}


def parse_plate(reply):
    """Extract (plate, confidence) from the model's reply; tolerant of extra text."""
    reply = reply.translate(_AR_DIGITS)
    m = re.search(r"\{.*\}", reply, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return str(d.get("plate", "")).replace(" ", "").upper(), float(d.get("confidence", 0))
        except (ValueError, TypeError):
            pass
    return re.sub(r"[^0-9A-Za-z]", "", reply).upper(), 0.0


class OpenAIClient:
    def __init__(self, model="gpt-4o"):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model

    def _ask(self, img, prompt):
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_to_b64(img)}"}},
            ]}],
        )
        return r.choices[0].message.content

    def read_plate(self, img):
        return parse_plate(self._ask(img, READ_PROMPT))

    def explain(self, img):
        return self._ask(img, EXPLAIN_PROMPT)


class GeminiClient:
    def __init__(self, model=None):
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        # Override with GEMINI_MODEL in .env if this name is not available for your key.
        self.model = genai.GenerativeModel(model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))

    def _ask(self, img, prompt):
        part = {"mime_type": "image/png", "data": base64.b64decode(img_to_b64(img))}
        return self.model.generate_content([prompt, part]).text

    def read_plate(self, img):
        return parse_plate(self._ask(img, READ_PROMPT))

    def explain(self, img):
        return self._ask(img, EXPLAIN_PROMPT)


if __name__ == "__main__":
    assert parse_plate('{"plate": "1234 abc", "confidence": 0.9}') == ("1234ABC", 0.9)
    assert parse_plate("1234 ABC")[0] == "1234ABC"
    print("llm_client parsing OK")
