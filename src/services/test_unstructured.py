# test_unstructured_imports.py
try:
    from unstructured.documents.elements import Table
    from unstructured.partition.pdf import partition_pdf
    print("Unstructured imports werken correct!")
except ModuleNotFoundError as e:
    print(f"Fout bij importeren van unstructured: {e}")