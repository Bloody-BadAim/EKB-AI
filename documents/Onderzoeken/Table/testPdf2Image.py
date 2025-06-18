import os
from pdf2image import convert_from_path

# Pad naar het PDF-bestand
pdf_path = "../attention.pdf"

# Map waar de afbeeldingen worden opgeslagen
output_dir = "images"
os.makedirs(output_dir, exist_ok=True)  # Zorg ervoor dat de map bestaat

# Converteer elke pagina naar een afbeelding
images = convert_from_path(pdf_path, dpi=300)  # dpi=300 voor betere kwaliteit

# Loop door de afbeeldingen en sla ze op
for i, img in enumerate(images):
    img_filename = os.path.join(output_dir, f"page_{i + 1}.png")
    img.save(img_filename, "PNG")
    print(f"✅ Pagina {i + 1} opgeslagen als: {img_filename}")

