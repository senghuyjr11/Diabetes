from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import torch

model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")


def chat(user_text=None, image_path=None):
    """
    Dynamic chat function supporting 3 input types:
    1. Text only: chat(user_text="What foods are good for diabetes?")
    2. Image only: chat(image_path="food.png")
    3. Image + Text: chat(user_text="Is this suitable?", image_path="food.png")
    """

    content = []
    images = []

    # Build content based on inputs
    if image_path:
        image = Image.open(image_path).convert("RGB")
        content.append({"type": "image", "image": image})
        images.append(image)

    if user_text:
        content.append({"type": "text", "text": user_text})
    elif image_path:
        # Default prompt for image-only input
        content.append({
            "type": "text",
            "text": "Analyze this food for a diabetic patient. Extract nutrition info and suggest if it's suitable."
        })

    messages = [{"role": "user", "content": content}]

    # Process
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=images if images else None,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)

    response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    return response


# Usage examples:
# 1. Text only
# print("=== Text Only ===")
# print(chat(user_text="What are good breakfast options for diabetic patients?"))
#
# # 2. Image only
# print("\n=== Image Only ===")
# print(chat(image_path="food.png"))

# 3. Image + Text
print("\n=== Image + Text ===")
print(chat(user_text="How much sugar is in this?", image_path="food.png"))