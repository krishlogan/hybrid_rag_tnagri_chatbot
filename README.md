# Tamil Nadu Paddy Schemes — Hybrid RAG Chatbot

An interactive Streamlit GenAI chatbot that answers questions about Tamil Nadu State and Central paddy schemes scraped from the **TNAU Agritech Portal**. It combines **Vector RAG (FAISS)** with a **Knowledge Graph (NetworkX)** and uses **OpenAI `gpt-4o-mini`** for grounded, transparent answers.

## Architecture

1. **Web Scraping (`scraper.py`)**: Extracts scheme content from the TNAU Agritech Portal, unwraps nested legacy HTML tables into clean structured Markdown (`data/schemes.md`).
2. **Vector RAG (`rag_pipeline.py`)**: Splits `data/schemes.md` by scheme heading, generates embeddings using `text-embedding-3-small`, and indexes them in **FAISS** (`IndexFlatIP` with L2 normalization for cosine similarity).
3. **Knowledge Graph (`kg_pipeline.py`)**: Uses `gpt-4o-mini` in JSON mode to extract typed entities (`Scheme`, `Subsidy_Incentive`, `Eligibility`, `Official`, `Category`) and relationships (`PROVIDES_BENEFIT`, `HAS_ELIGIBILITY`, `CONTACT_OFFICIAL`, `BELONGS_TO`) into a persistent **NetworkX** graph (`data/knowledge_graph.json`).
4. **Hybrid RAG Pipeline (`hybrid_rag.py`)**: Orchestrates Vector RAG and 1-hop Knowledge Graph retrieval independently or together, injecting the selected context into `gpt-4o-mini`.
5. **Streamlit UI (`app.py`)**: Provides an interactive chat interface with sidebar toggles (**Vector RAG**, **Knowledge Graph**, **Show Sources**), retrieval depth sliders, inspectable source expanders, and an interactive **Knowledge Graph Explorer** tab.

## Source Data

- [TNAU Agritech Portal — Paddy Schemes](https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs)

## Project Structure

```text
tn-agri-hybrid-rag/
├── app.py                  # Streamlit chatbot + interactive KG explorer
├── scraper.py              # TNAU HTML table scraper -> clean Markdown
├── rag_pipeline.py         # Heading-based chunking + FAISS vector index
├── kg_pipeline.py          # LLM entity/relation extraction + NetworkX KG
├── hybrid_rag.py           # Hybrid RAG orchestrator (Vector + KG + LLM)
├── requirements.txt        # Python dependencies
├── .env.example            # Template for OpenAI API key
├── .gitignore              # Keeps .env and venv/ out of Git
└── data/
    ├── schemes.md          # Cleaned Markdown output
    └── knowledge_graph.json# Cached Knowledge Graph (155 nodes, 174 edges)