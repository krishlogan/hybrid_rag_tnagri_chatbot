import json
import os
from typing import Dict, List
from dotenv import load_dotenv
import networkx as nx
from openai import OpenAI
from rag_pipeline import DATA_PATH, load_and_chunk_markdown

load_dotenv()

KG_PATH = os.path.join("data", "knowledge_graph.json")
LLM_MODEL = "gpt-4o-mini"

EXTRACTION_PROMPT = """You are an information extraction engine for Tamil Nadu agriculture schemes.
Extract structured Knowledge Graph triples from the scheme text below.

Use ONLY these entity types:
- Scheme
- Subsidy_Incentive
- Eligibility
- Official
- Category

Use ONLY these relationship types:
- PROVIDES_BENEFIT (Scheme -> Subsidy_Incentive)
- HAS_ELIGIBILITY (Scheme -> Eligibility)
- CONTACT_OFFICIAL (Scheme -> Official)
- BELONGS_TO (Scheme -> Category)

Return a valid JSON object with this exact shape:
{
  "nodes": [
    {"id": "exact short name", "type": "Scheme|Subsidy_Incentive|Eligibility|Official|Category"}
  ],
  "edges": [
    {"source": "exact node id", "target": "exact node id", "relation": "PROVIDES_BENEFIT|HAS_ELIGIBILITY|CONTACT_OFFICIAL|BELONGS_TO"}
  ]
}

Rules:
- Keep node IDs concise and consistent (e.g., "Seed Multiplication Scheme of Paddy", "Assistant Director of Agriculture").
- Extract concrete amounts/percentages if mentioned (e.g., "50% subsidy up to Rs. 500/ha").
- If a section is empty or has no scheme details, return {"nodes": [], "edges": []}.
"""


def extract_kg_from_chunk(client: OpenAI, chunk: Dict) -> Dict:
  user_content = f"Category: {chunk['category']}\n\n{chunk['text']}"
  response = client.chat.completions.create(
      model=LLM_MODEL,
      temperature=0,
      response_format={"type": "json_object"},
      messages=[
          {"role": "system", "content": EXTRACTION_PROMPT},
          {"role": "user", "content": user_content},
      ],
  )
  try:
    return json.loads(response.choices[0].message.content)
  except json.JSONDecodeError:
    return {"nodes": [], "edges": []}


def build_knowledge_graph(
    data_path: str = DATA_PATH, kg_path: str = KG_PATH
) -> nx.DiGraph:
  client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
  chunks = load_and_chunk_markdown(data_path)
  G = nx.DiGraph()

  print(f"Extracting Knowledge Graph from {len(chunks)} chunks using {LLM_MODEL}...")
  for i, chunk in enumerate(chunks, start=1):
    # Skip tiny header-only chunks
    if len(chunk["text"]) < 40:
      continue

    data = extract_kg_from_chunk(client, chunk)
    for node in data.get("nodes", []):
      nid = str(node.get("id", "")).strip()
      ntype = str(node.get("type", "Entity")).strip()
      if nid:
        G.add_node(nid, type=ntype)

    for edge in data.get("edges", []):
      src = str(edge.get("source", "")).strip()
      tgt = str(edge.get("target", "")).strip()
      rel = str(edge.get("relation", "RELATED_TO")).strip()
      if src and tgt:
        G.add_edge(src, tgt, relation=rel)

    print(f"  [{i}/{len(chunks)}] Processed: {chunk['title'][:55]}")

  os.makedirs(os.path.dirname(kg_path), exist_ok=True)
  graph_data = nx.node_link_data(G)
  with open(kg_path, "w", encoding="utf-8") as f:
    json.dump(graph_data, f, indent=2, ensure_ascii=False)

  print(
      f"\nSaved KG to {kg_path}: {G.number_of_nodes()} nodes, "
      f"{G.number_of_edges()} edges."
  )
  return G


class KnowledgeGraphRetriever:

  def __init__(self, kg_path: str = KG_PATH):
    if not os.path.exists(kg_path):
      self.graph = build_knowledge_graph(DATA_PATH, kg_path)
    else:
      with open(kg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
      self.graph = nx.node_link_graph(data)

  def search(self, query: str, max_triples: int = 12) -> List[Dict]:
    """
        Find graph nodes matching keywords in the query and return their
        connected triples (1-hop neighborhood).
        """
    stopwords = {
        "what", "is", "are", "the", "for", "and", "or", "in", "on", "to",
        "of", "a", "an", "who", "how", "can", "i", "get", "about", "schemes",
        "scheme", "tamil", "nadu", "paddy", "given", "under", "by", "with",
    }
    tokens = [
        t.strip("?.!,;:()\"'").lower()
        for t in query.split()
        if len(t) > 2 and t.strip("?.!,;:()\"'").lower() not in stopwords
    ]
    if not tokens:
      tokens = [query.lower().strip()]

    matched_nodes = []
    for node, attrs in self.graph.nodes(data=True):
      node_lower = node.lower()
      hits = sum(1 for tok in tokens if tok in node_lower)
      if hits > 0:
        matched_nodes.append((hits, node))

    matched_nodes.sort(key=lambda x: x[0], reverse=True)

    triples = []
    seen = set()

    for _, node in matched_nodes:
      # Outgoing edges (e.g., Scheme -> PROVIDES_BENEFIT -> Subsidy)
      for _, target, edata in self.graph.out_edges(node, data=True):
        key = (node, edata.get("relation", "RELATED_TO"), target)
        if key not in seen:
          seen.add(key)
          triples.append({
              "source": node,
              "source_type": self.graph.nodes[node].get("type", "Entity"),
              "relation": key[1],
              "target": target,
              "target_type": self.graph.nodes[target].get("type", "Entity"),
          })
      # Incoming edges (e.g., Scheme -> CONTACT_OFFICIAL -> Officer)
      for source, _, edata in self.graph.in_edges(node, data=True):
        key = (source, edata.get("relation", "RELATED_TO"), node)
        if key not in seen:
          seen.add(key)
          triples.append({
              "source": source,
              "source_type": self.graph.nodes[source].get("type", "Entity"),
              "relation": key[1],
              "target": node,
              "target_type": self.graph.nodes[node].get("type", "Entity"),
          })

      if len(triples) >= max_triples:
        break

    return triples[:max_triples]


if __name__ == "__main__":
  kg = KnowledgeGraphRetriever()
  print(
      f"\nLoaded KG with {kg.graph.number_of_nodes()} nodes and "
      f"{kg.graph.number_of_edges()} edges.\n"
  )

  test_query = "What subsidy or incentive is given for paddy seed production?"
  print(f"Test Query: {test_query}\n")
  for t in kg.search(test_query, max_triples=8):
    print(f"  ({t['source']}) --[{t['relation']}]--> ({t['target']})")