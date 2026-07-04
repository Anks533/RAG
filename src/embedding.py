import numpy as np
from sentence_transformers import SentenceTransformer
import data_loader
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter



class EmbeddingPipeline:
    def __init__(self, embedding_model:str = "all-MiniLM-L6-v2", chunk_size:int = 1000, chunk_overlap:int = 200):
        """ Initialize the EmbeddingPipeline with chunk size, overlap and separator """
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            separators=[
                "\n\n",
                "\n",
                " ",
            ],
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )


    def chunk_docs(self, docs: List[Document]) -> List[Document]:
        """ Split documents into chunks for embedding 
        
        Args:
            docs: List of documents to chunk

        Returns:
            List of chunked documents
        """
        chunks = self.splitter.split_documents(docs)
        print(f"[INFO] Split {len(docs)} documents into {len(chunks)} chunks")
        return chunks


    def embed_docs(self, chunks:List[Document]) -> np.ndarray:
        """ Embed chunks and create embeddings 
        
        Args:
            chunks: List of chunks to embed

        Returns:
            Numpy array of embeddings
        """
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"[INFO] Created {embeddings.shape} embeddings")
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """ Embed a query string """
        return self.model.encode([query]).astype("float32")
        
        

## Example usage
if __name__ == "__main__":
    docs = data_loader.load_all_docs("data")
    embedding_pipeline = EmbeddingPipeline()
    chunks = embedding_pipeline.chunk_docs(docs)
    embeddings = embedding_pipeline.embed_docs(chunks)
    print(f"[INFO] Example Embedding: {embeddings[0] if len(embeddings) > 0 else None}")
    

            




