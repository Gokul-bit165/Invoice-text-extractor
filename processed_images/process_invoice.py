import ollama
import json
import pandas as pd
import os
from paddleocr import PaddleOCR
from PIL import Image

def extract_text_with_paddleocr(image_path: str) -> str | None:
    """
    Uses PaddleOCR for high-accuracy text extraction from an image.
    Returns the extracted text as a single string.
    """
    try:
        print("Initializing PaddleOCR...")
        ocr_engine = PaddleOCR(use_textline_orientation=True, lang='en')
        print(f"Running OCR on image: {image_path}...")
        result = ocr_engine.predict(image_path)
        
        if result and result[0]:
            text_lines = [line[1][0] for line in result[0]]
            full_text = "\n".join(text_lines)
            print("✅ OCR Extraction Successful.")
            return full_text
        else:
            print("⚠️ No text was detected by PaddleOCR.")
            return None
    except Exception as e:
        print(f"❌ PaddleOCR Error: {e}")
        return None

def structure_data_with_llama3(text_content: str) -> dict | None:
    """
    Uses Llama 3 to parse raw text and return structured JSON data.
    """
    prompt = f"""
    You are an expert AI assistant specialized in invoice data extraction.
    Your task is to analyze the raw OCR text provided below and extract key information.
    
    Please extract the following fields:
    - invoice_no
    - invoice_date
    - customer_name
    - line_items (as a list of objects, where each object has "product_name", "qty", "rate", and "amount")
    - grand_total

    Return the output as a single, clean JSON object. Do not include any explanations,
    introductions, or conversational text outside of the JSON structure.

    Here is the raw OCR text:
    ---
    {text_content}
    ---
    """
    try:
        print("🤖 Sending text to Llama 3 for structuring...")
        response = ollama.chat(
            model='llama3',
            messages=[{'role': 'user', 'content': prompt}],
            format='json'
        )
        print("✅ Llama 3 responded successfully.")
        return json.loads(response['message']['content'])
    except Exception as e:
        print(f"❌ Llama 3 Error: {e}")
        return None

def save_to_csv(data: dict, csv_filepath: str):
    """
    Saves the structured data into a CSV file, with one row per line item.
    """
    try:
        df = pd.json_normalize(
            data,
            record_path=['line_items'],
            meta=['invoice_no', 'invoice_date', 'customer_name', 'grand_total']
        )
        file_exists = os.path.isfile(csv_filepath)
        df.to_csv(csv_filepath, mode='a', header=not file_exists, index=False)
        print(f"✅ Data successfully saved to {csv_filepath}")
    except Exception as e:
        print(f"❌ Error saving to CSV: {e}")

if __name__ == "__main__":
    # 1. IMPORTANT: Update this path to your new, high-quality image file.
    input_image_path = "processed_images/my_photo_binary.png"
    output_csv_path = "invoice_data.csv"
    
    # 2. Run the full pipeline
    raw_text = extract_text_with_paddleocr(input_image_path)
    
    if raw_text:
        # 3. Check the quality of the OCR text here
        print("\n--- Raw OCR Text Sent to Llama 3 ---")
        print(raw_text)
        print("-------------------------------------\n")
        
        structured_data = structure_data_with_llama3(raw_text)
        if structured_data:
            print("\n--- Final Structured Data ---")
            print(json.dumps(structured_data, indent=2))
            save_to_csv(structured_data, output_csv_path)
        else:
            print("\n⚠️ Llama 3 could not structure the data.")
    else:
        print("\n⚠️ OCR failed. Could not process the image.")