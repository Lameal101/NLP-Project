from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # Load environment variables from .env file

def call(text):
    result = ""

    client = Groq()
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
        {
            "role": "user",
            "content": f"{text}"
        }
        ],
        temperature=0.2,
        max_completion_tokens=2048,
        top_p=1,
        reasoning_effort="high",
        stream=True,
        stop=None
    )

    for chunk in completion:
        result += chunk.choices[0].delta.content or ""

    return result