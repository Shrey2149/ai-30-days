import chromadb
from pdf.chunk import fixed_chunks, load_pdf

def ingest(pdf_path):
    text = load_pdf(pdf_path)
    client = chromadb.PersistentClient(path = "./chroma_db") #library
    client.delete_collection("pdf_chunks") 
    collection = client.get_or_create_collection("pdf_chunks") #shelf
    chunks = fixed_chunks(text)
    collection.upsert(
        ids = [f"chunk-{i}" for i in range(len(chunks))],
        documents = chunks,
        metadatas = [{"source": pdf_path, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)




