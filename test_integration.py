"""Integration test for end-to-end AI API orchestration.

Verifies OpenRouter, Pollinations.ai, and gTTS APIs are fully
functional and return correct shapes/data.
"""

import os
from dotenv import load_dotenv
from engine import (
    NarrativeEngine,
    fetch_story_image,
    generate_audio_narrative
)

def run_integration_test():
    print("🚀 Starting End-to-End Orchestration Integration Test...")
    
    # 1. Load environment variables
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    api_url = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
    model_name = os.getenv("STORY_MODEL", "google/gemma-4-26b-a4b-it:free")
    
    if not api_key:
        print("❌ Error: OPENROUTER_API_KEY is not configured in .env file.")
        return False
        
    print(f"🔑 API Key found (starts with: {api_key[:8]}...)")
    print(f"🤖 Target Model: {model_name}")
    print(f"🌐 API URL: {api_url}")
    
    try:
        # 2. Instantiate engine
        engine = NarrativeEngine(api_key=api_key, model_name=model_name, api_url=api_url)
        
        # 3. Create chat session
        chat = engine.start_chat_session()
        print("✅ Narrative engine session created.")
        
        # 4. Generate system prompt
        prompt = engine.get_initial_system_prompt(genre="Sci-Fi", art_style="Synthwave")
        print("📝 System prompt generated.")
        
        # 5. Send message and wait for JSON response
        print("📡 Querying OpenRouter endpoint (this may take a few seconds)...")
        data = engine.send_message(chat, prompt)
        
        print("\n📥 Response received successfully!")
        print("-" * 50)
        print(f"📖 STORY TEXT:\n{data['story_text']}")
        print("-" * 50)
        print(f"🎨 IMAGE PROMPT:\n{data['image_prompt']}")
        print("-" * 50)
        print(f"🧭 OPTIONS:\n{data['options']}")
        print("-" * 50)
        
        # 6. Verify image retrieval
        print("\n🖼️ Testing Pollinations.ai image retrieval...")
        image = fetch_story_image(data["image_prompt"])
        if image:
            print(f"✅ Success! Image downloaded. Size: {image.size}")
        else:
            print("❌ Image retrieval returned None.")
            return False
            
        # 7. Verify audio generation
        print("\n🔊 Testing gTTS audio compilation...")
        audio = generate_audio_narrative(data["story_text"])
        if audio and len(audio) > 0:
            print(f"✅ Success! Audio narrative compiled: {len(audio)} bytes.")
        else:
            print("❌ Audio generation returned empty or None.")
            return False
            
        print("\n🎉 ALL WORKFLOWS RESPONDED SUCCESSFULLY! Integration test passed.")
        return True

    except Exception as e:
        print(f"\n❌ Integration Test Failed with Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_integration_test()
    exit(0 if success else 1)
