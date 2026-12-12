from dotenv import load_dotenv
from ai_provider import get_provider

load_dotenv()

provider = get_provider()

print("Success!")
print("Provider:", type(provider).__name__)

try:
    response = provider.generate("Say hello in Arabic")
    print("Response:", response)
except Exception as e:
    print("Error:", e)