import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

def run_qwen_hf():
    # Pick your targeted size variant cached on your server (e.g., 3B or 7B)
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    
    print("⏳ Loading Qwen2.5-VL Vision-Language core onto GPU hardware...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", # Highly recommended for Qwen vision speeds
        device_map="auto"
    ).eval()
    
    # Qwen relies on a Processor to encode images/videos rather than a basic Tokenizer
    processor = AutoProcessor.from_pretrained(model_id)
    
    # Recreate your mock asset context
    test_image = Image.new("RGB", (512, 512), color="blue") 
    user_query = "What is the primary color of this interface element?"
    
    # Structure the standard nested vision message block
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": test_image},
                {"type": "text", "text": user_query}
            ]
        }
    ]
    
    print("⚡ Preprocessing visual layout matrix...")
    # Prepare the structured prompt inputs 
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = processor.image_processor(images=test_image, return_tensors="pt"), None
    
    inputs = processor(
        text=[text_prompt],
        images=test_image,
        padding=True,
        return_tensors="pt"
    ).to("cuda") # Send execution tensors directly to your GPU memory space
    
    print("🔮 Model generating inference tokens...")
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128)
        # Strip away prompt headers to keep output text clean
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
    print("\n📝 Qwen2.5-VL Transformers Output:\n")
    print(output_text[0])

if __name__ == "__main__":
    run_qwen_hf()