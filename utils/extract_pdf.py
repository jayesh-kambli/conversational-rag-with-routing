from pypdf import PdfReader

def extract_text(file):
    reader = PdfReader(file)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text())
    return '\n'.join(pages)
