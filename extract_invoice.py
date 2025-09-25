import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from PIL import Image
import re

# --- Configuration ---
MODEL_ID = "nanonets/Nanonets-OCR-s"
# Set the path to your uploaded invoice image
IMAGE_PATH = "my_photo_grayscale.png" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
if DEVICE == "cpu":
    print("Warning: This model is very large and will be extremely slow on a CPU.")

# --- Load the Model ---
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 # Use bfloat16 for better performance
    ).to(DEVICE)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Please ensure you have a compatible GPU with sufficient VRAM (>16GB).")
    exit()

# --- Prepare the Prompt and Image ---
# This prompt guides the model to interpret the document correctly.
prompt = "This is an invoice. Extract all text content. Format the line items into a markdown table."

try:
    image = Image.open(IMAGE_PATH).convert("RGB")
except FileNotFoundError:
    print(f"❌ Error: The image file was not found at '{IMAGE_PATH}'")
    exit()

messages = [
    {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt}
    ]}
]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

# --- Generate the OCR Output ---
print("\nProcessing invoice... ⏳")
generation_kwargs = {
    "max_new_tokens": 4096,
    "do_sample": False,
    "num_beams": 1,
}

generated_text = model.generate_from_inputs(inputs, **generation_kwargs)

# Clean the model's raw output to only show the extracted text
cleaned_text = re.sub(r"\[INST\].*?\[/INST\]", "", generated_text, flags=re.DOTALL).strip()

# --- Display the Result ---
print("\n--- ✨ Extracted Invoice Data (Markdown) ---")
print(cleaned_text)