import camelot

pdf_path = "../attention.pdf"
tables = camelot.read_pdf(pdf_path, pages="all")


# Iterate through tables and export them as DataFrames or HTML
for i, table in enumerate(tables):
    print(f"Table from Page {i + 1}:\n")
    print(table.df)  # Convert to DataFrame
    print("\n")
    # Export to HTML
    table.to_html(f"table_page_{i + 1}.html")
    print(f"✅ Table from Page {i + 1} saved as HTML.")
    # Export to CSV