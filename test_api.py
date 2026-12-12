import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

print(f"✅ المفتاح: {api_key[:20]}...")

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="قل مرحباً بالعربية"
    )
    print("✅ نجح الاتصال!")
    print("🤖 رد Gemini:", response.text)
except Exception as e:
    print("❌ خطأ:", e)