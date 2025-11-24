import google.generativeai as genai
import os

# Configuration from app.py
API_KEY = "AIzaSyAhXxHgX1vmU5P_HiLopkxUzHMZKaR8hDk"
PREFERRED_MODEL = "models/gemini-2.5-flash"

print(f"Testing API Key with model: {PREFERRED_MODEL}")

genai.configure(api_key=API_KEY)

try:
    model = genai.GenerativeModel(PREFERRED_MODEL)
    response = model.generate_content("Reply with 'API Key is working!' if you receive this.")
    print(f"SUCCESS: {response.text}")
except Exception as e:
    print(f"FAILED: {e}")
    print("\nListing available models for this key:")
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"- {m.name}")
    except Exception as list_error:
        print(f"Could not list models: {list_error}")
