from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import torch

# --- Configuration ---
IMAGE_PATH = r"C:\Users\Admin\varun\nanonets-2\processed_images\my_photo_blurred.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

# --- Load the Advanced OCR Model ---
# This model handles both text detection and recognition
try:
    print("Loading Doctr model... (This may take a moment on first run)")
    model = ocr_predictor(pretrained=True).to(DEVICE)
    print("✅ Doctr model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# --- Load and Process the Image ---
try:
    print(f"\nProcessing invoice: {IMAGE_PATH}... ⏳")
    # Load the image using Doctr's helper function
    doc = DocumentFile.from_images([IMAGE_PATH])
    
    # Analyze the document
    result = model(doc)
    
    # --- Display the Result ---
    print("\n--- 📄 Extracted Text & Layout ---")
    # The result object can be exported to a simple dictionary
    output = result.export()
    
    # Loop through the pages and blocks to print the text
    for page in output['pages']:
        for block in page['blocks']:
            for line in block['lines']:
                # Join the words in the line to form a sentence
                print(" ".join([word['value'] for word in line['words']]))

except FileNotFoundError:
    print(f"❌ Error: The image file was not found at '{IMAGE_PATH}'")
except Exception as e:
    print(f"An error occurred: {e}")