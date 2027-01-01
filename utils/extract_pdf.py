from docling.document_converter import DocumentConverter


def extract_document(file_path):

    print("1. Initializing Docling...")
    converter = DocumentConverter()

    print("2. Starting PDF conversion...")
    result = converter.convert(file_path)

    print("3. PDF conversion completed!")
    print("4. Exporting Markdown...")

    markdown_content = result.document.export_to_markdown()

    print("5. Markdown export completed!")

    return markdown_content