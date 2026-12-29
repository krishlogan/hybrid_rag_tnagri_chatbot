import os
from typing import Dict, List
from dotenv import load_dotenv
from kg_pipeline import KnowledgeGraphRetriever
from openai import OpenAI
from rag_pipeline import VectorRAG

load_dotenv()

LLM_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are an expert assistant on Tamil Nadu Agriculture and Paddy Schemes from the TNAU Agritech Portal.
Answer the user's question accurately using ONLY the provided context (Vector RAG document chunks and/or Knowledge Graph triples).

Guidelines:
- Clearly state scheme names, subsidies/incentives, eligibility criteria, and the officer to contact whenever present in the context.
- If both State and Central schemes apply, organize them clearly.
- If the provided context does not contain the answer, say so honestly instead of guessing.
- Keep answers concise, structured, and easy for a farmer or reviewer to read.
"""


class HybridRAGPipeline:

  def __init__(self):
    self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    self.vector_rag = VectorRAG()
    self.kg_retriever = KnowledgeGraphRetriever()

  def query(
      self,
      question: str,
      use_vector: bool = True,
      use_kg: bool = True,
      top_k: int = 4,
      max_triples: int = 12,
  ) -> Dict:
    vector_results: List[Dict] = []
    kg_results: List[Dict] = []
    context_parts: List[str] = []

    if use_vector:
      vector_results = self.vector_rag.search(question, top_k=top_k)
      if vector_results:
        vec_text = "\n\n".join(
            f"[Chunk {i+1} | Score: {r['score']} | Category: {r['category']}]\n{r['text']}"
            for i, r in enumerate(vector_results)
        )
        context_parts.append(f"### Vector RAG Document Context\n{vec_text}")

    if use_kg:
      kg_results = self.kg_retriever.search(question, max_triples=max_triples)
      if kg_results:
        kg_text = "\n".join(
            f"- ({t['source']} [{t['source_type']}]) --[{t['relation']}]--> "
            f"({t['target']} [{t['target_type']}])"
            for t in kg_results
        )
        context_parts.append(f"### Knowledge Graph Triples\n{kg_text}")

    if not context_parts:
      return {
          "answer": (
              "Both Vector RAG and Knowledge Graph retrieval are turned off "
              "(or returned no matches). Please enable at least one retrieval "
              "source in the sidebar."
          ),
          "vector_results": [],
          "kg_results": [],
      }

    combined_context = "\n\n---\n\n".join(context_parts)

    response = self.client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{combined_context}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "vector_results": vector_results,
        "kg_results": kg_results,
    }


if __name__ == "__main__":
  pipeline = HybridRAGPipeline()
  q = "What subsidy or incentive is given for paddy seed production and who should I contact?"
  print(f"Question: {q}\n")
  res = pipeline.query(q, use_vector=True, use_kg=True)
  print("=== ANSWER ===")
  print(res["answer"])
  print(
      f"\n[Retrieved {len(res['vector_results'])} vector chunks and "
      f"{len(res['kg_results'])} KG triples]"
  )