import fitz  # PyMuPDF
import os

# Pad naar het PDF-bestand
pdf_path = "../example.pdf"

# Zorg ervoor dat de map 'images' bestaat
output_dir = "images"
os.makedirs(output_dir, exist_ok=True)

# Open het PDF-bestand
pdf_document = fitz.open(pdf_path)

# Loop door alle pagina's in de PDF
for page_num in range(len(pdf_document)):
    page = pdf_document[page_num]
    images = page.get_images(full=True)

    print(f"Pagina {page_num + 1}: {len(images)} afbeeldingen gevonden.")

    # Loop door de gevonden afbeeldingen
    for img_index, img in enumerate(images):
        xref = img[0]  # Referentie naar de afbeelding
        base_image = pdf_document.extract_image(xref)

        if base_image:  # Controleer of er een afbeelding is geëxtraheerd
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]  # Bestandsextensie ('png', 'jpg', etc.)

            # Opslaan van de afbeelding
            img_filename = os.path.join(output_dir, f"extracted_image_{page_num + 1}_{img_index + 1}.{image_ext}")
            with open(img_filename, "wb") as img_file:
                img_file.write(image_bytes)

            print(f"✅ Afbeelding opgeslagen als: {img_filename}")

# Sluit het PDF-bestand
pdf_document.close()
