from pypdf import PdfReader

reader = PdfReader("/Users/shreymittal/Desktop/ai-30-days/pdf/Resume-ShreyMittal (1).pdf")
text = "\n".join(page.extract_text() or "" for page in reader.pages)
print(len(reader.pages), " pages ", len(text), " characters")
print(text[:500])

def fixed_chunks(text, size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += size-overlap
    return chunks

def para_chunks(text,max_size = 500):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for p in paras:
        if(len(current) + len(p) > max_size and current):
            chunks.append(current)
            current = ""
        current += p+ "\n\n"
    if current:
        chunks.append(current)
    return chunks

a = fixed_chunks(text)
b = para_chunks(text)
print("Fixed:", len(a), "chunks | Paragraph:", len(b), "chunks")
print("--- Fixed #3 ---\n", a[4])
print("--- Paragraph #3 ---\n", b[0])