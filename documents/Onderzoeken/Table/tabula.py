from tabula import convert_into

pdf_path = "attention.pdf"

print("Extractie met Tabula...")
convert_into(pdf_path, "tabula_output.csv", output_format="csv", pages="all")
print("Tabula: Tabellen geëxporteerd naar 'tabula_output.csv'.")
