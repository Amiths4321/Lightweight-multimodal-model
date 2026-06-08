from pathlib import Path
from ollama import Client

def run_local_omni():
    # Target your local on-device Ollama instance
    client = Client(host="http://localhost:11434")
    
    # Drop any image file (dashboard, chart, or photo) into your current directory
    local_image = "device_context.png"
    
    try:
        # Convert local image into a memory-buffered byte stream
        image_bytes = Path(local_image).read_bytes()
        
        print(f"🤖 Processing multi-modal token array via Gemma 3...")
        response = client.chat(
            model="gemma3:4b", # Explicitly using the lightweight 4B on-device variant
            messages=[
                {
                    "role": "user",
                    "content": "Parse this image context. Describe the visual layout and any actionable objects.",
                    "images": [image_bytes]
                }
            ],
            options={"temperature": 0.1}
        )
        
        print("\n📝 Local Gemma 3 Output:\n")
        print(response.message.content)
        
    except FileNotFoundError:
        print(f"❌ Error: Please save an image as '{local_image}' in this directory first.")

if __name__ == "__main__":
    run_local_omni()