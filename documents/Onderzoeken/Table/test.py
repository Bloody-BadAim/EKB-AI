import os
from PIL import Image
import pytesseract

# Map waar de afbeeldingen zijn opgeslagen
image_dir = r"C:\Users\Micha\Documents\School\AI Minor\Project\Test\Table\images"

# Controleer of de map bestaat
if not os.path.exists(image_dir):
    print(f"❌ Directory not found: {image_dir}")
    exit()

# OCR uitvoeren op elke afbeelding
extracted_texts = []
for image_file in sorted(os.listdir(image_dir)):
    if image_file.endswith(".png"):
        image_path = os.path.join(image_dir, image_file)
        text = pytesseract.image_to_string(Image.open(image_path), lang="eng")
        extracted_texts.append(text)
        print(f"✅ Tekst geëxtraheerd uit: {image_file}")

# Combineer alle teksten
full_text = "\n".join(extracted_texts)

# Opslaan in een tekstbestand
with open("extracted_text.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print("✅ Alle tekst geëxtraheerd en opgeslagen in 'extracted_text.txt'")