from pathlib import Path
from PIL import Image
import io
from ollama import Client

def run_remote_qwen():
    # 1. Point to your remote GPU server node
    client = Client(host="http://10.22.39.192:11434")
    
    # 2. Recreate your mock visual asset locally in memory
    test_image = Image.new("RGB", (512, 512), color="blue") 
    
    # Compress the PIL image into raw bytes for network transmission
    img_byte_arr = io.BytesIO()
    test_image.save(img_byte_arr, format='PNG')
    image_bytes = img_byte_arr.getvalue()
    
    user_query = "What is the primary color of this interface element?"
    
    try:
        print("📡 Transmitting mock interface element to remote Qwen2.5-VL...")
        response = client.chat(
            model="qwen2.5vl:latest",
            messages=[
                {
                    "role": "user",
                    "content": user_query,
                    "images": [image_bytes] # Direct raw byte network stream
                }
            ],
            options={"temperature": 0.0}
        )
        
        print("\n📝 Qwen2.5-VL Response:\n")
        print(response.message.content)
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")

if __name__ == "__main__":
    run_remote_qwen()