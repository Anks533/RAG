import os
from embedding import EmbeddingPipeline
from data_loader import load_all_docs
from vector_store import FAISSVectorStore

def setup_pipeline(data_dir, persist_dir, force_recreate=False):

    # Check if vector store already exists
    if os.path.exists(persist_dir) and os.path.exists(os.path.join(persist_dir, "index.faiss")) and not force_recreate:
        print(f"Vector store already exists at {persist_dir}")
        return

    # 1. Load documents
    docs = load_all_docs(data_dir)
    
    # 2. Split documents
    embedding_pipeline = EmbeddingPipeline()
    chunks = embedding_pipeline.chunk_docs(docs)
    
    # 3. Create embeddings
    embeddings = embedding_pipeline.embed_docs(chunks)
    
    # 4. Create vector store
    vector_store = FAISSVectorStore(persist_dir=persist_dir, vector_dimension=embeddings.shape[1])
    
    # 5. Add embeddings to vector store
    metadatas = [{"text": chunk.page_content} for chunk in chunks]
    vector_store.add_embeddings(embeddings, metadata=metadatas)
    
    # 6. Save vector store
    vector_store.save()
    
    print(f"Successfully ingested {len(chunks)} chunks.")

if __name__ == "__main__":
    setup_pipeline("data", "faiss_store")