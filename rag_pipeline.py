import os
import re
from typing import Dict, List
from dotenv import load_dotenv
import faiss
import numpy as np
from openai import OpenAI

load_dotenv()

DATA_PATH = os.path.join("data", "schemes.md")
EMBED_MODEL = "text-embedding-3-small"


def load_and_chunk_markdown(
    file_path: str = DATA_PATH, max_chars: int = 1800
) -> List[Dict]:
  """
    Split the cleaned Markdown by scheme headings (## / ###) so each scheme's
    benefits, eligibility, and officer stay together in the same chunk.
    """
  with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

  # Split while keeping section headers intact
  sections = re.split(r"(?=^#{2,3}\s+)", text, flags=re.MULTILINE)
  chunks = []
  current_category = "General"

  for sec in sections:
    sec = sec.strip()
    if not sec:
      continue

    # Track top-level category (State Level Schemes / Central Schemes)
    if sec.startswith("## "):
      header_line = sec.splitlines()[0].replace("## ", "").strip()
      current_category = header_line
      # Skip empty category-only headers
      if len(sec.splitlines()) <= 1:
        continue

    title = sec.splitlines()[0].lstrip("#").strip()

    # If a single section is unusually long, split on blank lines
    if len(sec) > max_chars:
      parts = sec.split("\n\n")
      buffer = f"### {title}\n"
      for part in parts[1:]:
        if len(buffer) + len(part) > max_chars:
          chunks.append({
              "id": len(chunks),
              "category": current_category,
              "title": title,
              "text": buffer.strip(),
          })
          buffer = f"### {title}\n" + part + "\n\n"
        else:
          buffer += part + "\n\n"
      if buffer.strip():
        chunks.append({
            "id": len(chunks),
            "category": current_category,
            "title": title,
            "text": buffer.strip(),
        })
    else:
      chunks.append({
          "id": len(chunks),
          "category": current_category,
          "title": title,
          "text": sec,
      })

  return chunks


class VectorRAG:

  def __init__(self, data_path: str = DATA_PATH):
    self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    self.chunks = load_and_chunk_markdown(data_path)
    self.index = None
    self._build_index()

  def _get_embeddings(self, texts: List[str]) -> np.ndarray:
    response = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = np.array(
        [item.embedding for item in response.data], dtype="float32"
    )
    # Normalize for cosine similarity using IndexFlatIP
    faiss.normalize_L2(vectors)
    return vectors

  def _build_index(self) -> None:
    if not self.chunks:
      raise ValueError(
          "No chunks found in data/schemes.md. Run scraper.py first."
      )
    texts = [c["text"] for c in self.chunks]
    embeddings = self._get_embeddings(texts)
    dim = embeddings.shape[1]
    self.index = faiss.IndexFlatIP(dim)
    self.index.add(embeddings)

  def search(self, query: str, top_k: int = 4) -> List[Dict]:
    query_vec = self._get_embeddings([query])
    scores, indices = self.index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
      if idx == -1:
        continue
      chunk = self.chunks[idx].copy()
      chunk["score"] = round(float(score), 4)
      results.append(chunk)
    return results


if __name__ == "__main__":
  rag = VectorRAG()
  print(f"Indexed {len(rag.chunks)} scheme chunks into FAISS.\n")

  test_query = "What subsidy or incentive is given for paddy seed production?"
  print(f"Test Query: {test_query}\n")
  for res in rag.search(test_query, top_k=3):
    print(
        f"[{res['score']}] ({res['category']}) {res['title']}\n"
        f"{res['text'][:200]}...\n"
    )