from vector_store import FAISSVectorStore
from embedding import EmbeddingPipeline
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()



class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store"):
        self.vector_store = FAISSVectorStore(persist_dir)
        self.embedding_pipeline = EmbeddingPipeline()
        self.vector_store.load()
        self.llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=200, temperature=0.7)
        
        
    def search(self, query_string: str, k: int = 5) -> list[dict]:
        embed_query = self.embedding_pipeline.embed_query(query_string)
        results = self.vector_store.search(embed_query, k)
        texts = [r['metadata']['text'] for r in results]
        context = "\n\n".join(texts)
        prompt = f"Summarize the following Context based on the Query. Context: {context}\n\nQuery: {query_string}\n\nAnswer:"
        response = self.llm.invoke([prompt])
        return {"response": response.content}



if __name__ == "__main__":
    rag_search = RAGSearch()
    response = rag_search.search("How Micro Frontends Work?")
    print(response)
        
        