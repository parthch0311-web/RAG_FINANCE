import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# .env ko script ke folder se hi load karo (kahin se bhi run karo, chalega)
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise SystemExit(
        f".env se OPENROUTER_API_KEY nahi mili. File check karo: {env_path}"
    )

print(f"Key loaded: {api_key[:10]}... (length {len(api_key)})")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

reply = client.chat.completions.create(
    model="deepseek/deepseek-chat",
    messages=[{"role": "user", "content": "Tell me about RAG."}],
)
print(reply.choices[0].message.content)