import os

from dotenv import load_dotenv

from src.mas import MAS


load_dotenv()

OPENAI_API_KEY = os.environ.get("ITMO_OPENAI_API_KEY", "")
base_url = os.environ.get("ITMO_LITELLM_BASE_URL", "http://localhost:34000/v1")
model_name = os.environ.get("ITMO_LLM_MODEL_NAME", "qwen3-32b")

mas = MAS(
    base_url=base_url,
    OPENAI_API_KEY=OPENAI_API_KEY,
    model_name=model_name,
)

print("=========")
res = mas("I'm a 40yo male with 250 pounds of weight. What should I do to lose weight?")
print(res)