
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv(
    "GEMINI_MODEL", "gemini-3.8-flash"
)

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing from .env"
    )

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


def generate_answer(prompt, system_instruction=None):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned no text.")

    return response.text


# Test API connection
if __name__ == "__main__":

    print("Testing Gemini API...")

    answer = generate_answer(
        "Explain Retrieval-Augmented Generation "
        "in three simple sentences."
    )

    print("\nGemini API Response:\n")
    print(answer)

    print("\nGemini API connected successfully!")
