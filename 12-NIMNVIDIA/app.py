import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

completion = client.chat.completions.create(
    model="thinkingmachines/inkling-2-mini",
    messages=[
        {
            "role": "user",
            "content": "Explain machine learning in simple terms."
        }
    ],
    temperature=0.7,
    max_tokens=512
)

print(completion.choices[0].message.content)