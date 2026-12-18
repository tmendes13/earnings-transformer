import re
from pathlib import Path
from bs4 import BeautifulSoup
import pdfplumber

def clean_whitespace(text: str) -> str:
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def extract_from_html(file_path: str) -> str:
    html = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "table"]):
        tag.decompose()

    blocks = []
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "div"]):
        if elem.name == "div" and elem.find(["div", "p", "li"]):
            continue

        text = elem.get_text(" ", strip=True)
        if len(text) > 20 and any(c.isalpha() for c in text):
            blocks.append(text)

    return clean_whitespace("\n\n".join(blocks))

def extract_from_pdf(file_path: str) -> str:
    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text(layout=False)
            if text:
                pages_text.append(text)

    return clean_whitespace("\n\n".join(pages_text))

def extract_document(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext in [".html", ".htm"]:
        return extract_from_html(file_path)
    elif ext == ".pdf":
        return extract_from_pdf(file_path)
    elif ext in [".txt", ".md"]:
        return clean_whitespace(Path(file_path).read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Formato não suportado: {ext}")
