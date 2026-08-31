import pypdf

CHARS_PER_TOKEN = 4


def extract_text(pdf_path):
    reader = pypdf.PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text, chunk_size=4000):
    target_chars = chunk_size * CHARS_PER_TOKEN
    paragraphs = [p for p in text.split("\n\n") if p.strip()]

    chunks, current, current_len = [], [], 0
    for para in paragraphs:
        para_len = len(para)
        if para_len > target_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            for i in range(0, para_len, target_chars):
                chunks.append(para[i:i + target_chars])
            continue
        if current_len + para_len > target_chars:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(para)
        current_len += para_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks
