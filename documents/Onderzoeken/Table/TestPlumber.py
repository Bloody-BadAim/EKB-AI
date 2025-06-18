import pdfplumber
import pandas as pd

pdf_path = "../attention.pdf"

table_settings = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines"
}

with pdfplumber.open(pdf_path) as pdf:
    all_tables = []
    for page in pdf.pages:
        table = page.extract_table(table_settings)
        if table:
            df = pd.DataFrame(table[1:], columns=table[0])
            all_tables.append(df)

for i, table_df in enumerate(all_tables):
    print(f"Table from Page {i + 1}:\n")
    print(table_df)
    print("\n")
