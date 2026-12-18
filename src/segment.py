import re
import nltk

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

SECTION_HEADING_RULES = [
    ("outlook", r"^(outlook|fourth quarter.*outlook|q[1-4].*outlook|guidance)$"),
    ("highlights", r"^(highlights|quarterly highlights|financial highlights|third quarter.*highlights)$"),
    ("qa", r"^(questions and answers|question-and-answer|q&a session)$"),
    ("prepared_remarks", r"^(prepared remarks|management discussion|cfo commentary)$"),
    ("boilerplate", r"^(non-gaap financial measures|about [a-z0-9\s]+|forward-looking statements|safe harbor)$"),
]

BOILERPLATE_PATTERNS = [
    r"forward-looking statements",
    r"safe harbor",
    r"private securities litigation reform act",
    r"non-gaap financial measures",
    r"reconciliation of gaap to non-gaap",
    r"are trademarks and/or registered trademarks",
    r"disclaims any obligation to update",
    r"important factors that could cause actual results to differ",
    r"no longer exclude stock-based compensation",
    r"for further information, contact",
]

TABLE_FRAGMENT_PATTERNS = [
    r"^\(in millions",
    r"^\(in thousands",
    r"^for the (three|six|nine|twelve) months ended",
    r"^for the quarter ended",
    r"^three months ended",
    r"^condensed consolidated",
]

def is_heading(paragraph: str) -> bool:
    p = paragraph.strip()
    if len(p) > 90 or p.endswith(".") or p.startswith(("•", "-", "*", "▪")):
        return False
    return True

def detect_section(paragraph: str, current_section: str) -> str:
    if not is_heading(paragraph):
        return current_section

    lower = paragraph.strip().lower()
    for section_name, pattern in SECTION_HEADING_RULES:
        if re.search(pattern, lower):
            return section_name
    return current_section

def is_boilerplate_sentence(sent: str) -> bool:
    lower = sent.lower()
    return any(re.search(pat, lower) for pat in BOILERPLATE_PATTERNS)

def is_slide_or_table_artifact(s: str) -> bool:
    """Detects slide decks / table dumps like '16 | | Q3 2026 FINANCIAL RESULTS... ▪ Began sampling...'"""
    # Separadores de tabela/slide ou bullets internos típicos de apresentações
    if "|" in s or "▪" in s or "■" in s:
        return True
    # Começa com número de página seguido de separador ou título em maiúsculas (ex: "16 Q3 2026 FINANCIAL...")
    if re.match(r"^\d{1,3}\s+[A-Z]{2,}", s):
        return True
    # Excesso de palavras capitalizadas (títulos de gráficos colados sem pontuação)
    words = s.split()
    title_words = sum(1 for w in words if w[0].isupper())
    if len(words) >= 8 and (title_words / len(words)) > 0.65:
        return True
    return False

def is_valid_prose_sentence(sent: str) -> bool:
    s = sent.strip()
    s_clean = re.sub(r"^[•\-\*▪]\s*", "", s)
    words = s_clean.split()

    if len(words) < 6 or len(words) > 80:
        return False

    if not (s_clean[0].isupper() or s_clean[0].isdigit()):
        return False

    if is_slide_or_table_artifact(s_clean):
        return False

    alpha_chars = sum(c.isalpha() for c in s_clean)
    if alpha_chars / max(len(s_clean), 1) < 0.65:
        return False

    lower = s_clean.lower()
    if any(re.search(pat, lower) for pat in TABLE_FRAGMENT_PATTERNS):
        return False

    if s_clean[-1] not in ".!?" or s_clean.isupper():
        return False

    return True

def segment_document(
    clean_text: str, company: str, quarter: str, source: str
) -> list[dict]:
    paragraphs = [p.strip() for p in clean_text.split("\n\n") if p.strip()]
    current_section = "general"
    records = []

    for para in paragraphs:
        new_section = detect_section(para, current_section)
        if new_section != current_section:
            current_section = new_section
            continue

        if current_section == "boilerplate":
            continue

        sentences = nltk.sent_tokenize(para)
        for sent in sentences:
            sent = re.sub(r"^[•\-\*▪]\s*", "", sent.strip())
            if not is_valid_prose_sentence(sent):
                continue

            section = "boilerplate" if is_boilerplate_sentence(sent) else current_section
            records.append({
                "sentence": sent,
                "company": company,
                "quarter": quarter,
                "section": section,
                "source": source,
            })

    return records
