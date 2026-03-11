"""
RAG Pipeline with LangChain + Qdrant

Flow:
    1. Load documents into a vector store (Qdrant)
    2. User asks a question
    3. Vector search retrieves relevant documents
    4. LLM generates an answer using those documents as context

Run:

    uvicorn concepts_copy.rag_api:app --reload --port 9006

Test:
    http://localhost:9006/docs
"""

import json
import os
from typing import Any
from dotenv import load_dotenv
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv(Path(__file__).parent / '.env')

KNOWLEDGE_FILE = Path(__file__).parent / 'farming_knowledge_06.json'
PROMPTS_FILE = Path(__file__).parent / 'prompts_06.json'

from google.genai import Client
from sentence_transformers import SentenceTransformer
from qdrant_ingestion import QdrantIngestion
class SimpleVectorStore:
   def __init__(self,knowledge_path: Path | None=None):
      self.collection_name='farming_docs'
      self.ingestion=QdrantIngestion(collection_name=self.collection_name)
      self.encoder=SentenceTransformer('all-MiniLM-L6-v2')
      if knowledge_path:
         self.ingestion.load_and_ingest(knowledge_path, self.encoder)

   def search(self, query: str, n_results: int = 3) -> list:
        query_vector=self.encoder.encode(query).tolist()
        results=self.ingestion.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=n_results
        )
        return [
            {
                "content":hit.payload["content"],
                "metadata":hit.payload["metadata"],
                "distance":hit.score,
            }
            for hit in results.points
        ]

class LLMProvider:
    def __init__(self, prompts: dict):
        self.prompts = prompts
        self.llm = None

        try:
            self.llm = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=0.2,
            )
        except Exception as e:
            raise RuntimeError("LLM INITIALIZATION ERROR") from e
        
    def generate(self,question:str,context:str) -> str:
        from langchain_core.messages import HumanMessage,SystemMessage

        messages=[
            SystemMessage(content=self.prompts["system_prompt"]),
            HumanMessage(
                content=self.prompts["human_prompt_template"].format(
                    context=context,
                    question=question,
                )
            ),
        ]
        response=self.llm.invoke(messages)
        return response.content if response else "No response from LLM"


class RAGPipeline:
    def __init__(
            self,
            knowledge_path=KNOWLEDGE_FILE,
            prompts_path=PROMPTS_FILE
    ):
        self.prompts=self._load_json(prompts_path)
        self.vector_store=SimpleVectorStore(knowledge_path=knowledge_path)
        self.llm=LLMProvider(prompts=self.prompts)

    def _load_json(self,path: Path) -> dict | list:
        with path.open("r",encoding="utf-8") as f:
            return json.load(f)
    def query(self,question:str, n_results:int=3) -> str:
        results=self.vector_store.search(question,n_results=n_results)

        context_parts=[]
        sources=[]
        for i,result in enumerate[Any](results,1):
            context_parts.append(f"Source {i}:\n{result['content']}")
            sources.append(
                {
                    "source_id":i,
                    "crop":result["metadata"].get("crop"),
                    "topic":result["metadata"].get("topic"),
                    "relevance_score": round(result.get("distance",0),4),
                }
            )
        context="\n\n".join(context_parts)
        answer=self.llm.generate(question,context)
        return {
            "answer":answer,
            "sources":sources,
            "question":question,
            "num_sources_used":len(sources),
        }