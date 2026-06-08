import base64
import io
import requests
from PIL import Image

OLLAMA_HOST = "http://10.22.39.192:11434"
MODEL = "qwen2.5vl:latest"

def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def run_qwen_ollama():
    test_image = Image.new("RGB", (512, 512), color="blue")
    user_query = "What is the primary color of this interface element?"

    print(f"Connecting to Ollama at {OLLAMA_HOST} using model: {MODEL}")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": user_query,
                "images": [image_to_base64(test_image)]
            }
        ],
        "stream": False
    }

    print("Sending image + query to remote GPU...")
    response = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=120)
    response.raise_for_status()

    result = response.json()
    print("\nQwen2.5-VL Output:\n")
    print(result["message"]["content"])

if __name__ == "__main__":
    run_qwen_ollama()
