import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from hybrid_rag import HybridRAGPipeline

st.set_page_config(
    page_title="TN Agri Schemes Hybrid RAG Chatbot",
    page_icon="🌾",
    layout="wide",
)

NODE_COLORS = {
    "Scheme": "#2E7D32",             # Green
    "Subsidy_Incentive": "#F9A825",  # Amber
    "Eligibility": "#1565C0",        # Blue
    "Official": "#6A1B9A",           # Purple
    "Category": "#C62828",           # Red
}

st.title("🌾 Tamil Nadu Paddy Schemes — Hybrid RAG Chatbot")
st.caption(
    "Powered by **FAISS Vector RAG** + **NetworkX Knowledge Graph** + "
    "**gpt-4o-mini** | Source: TNAU Agritech Portal"
)


@st.cache_resource(show_spinner="Loading Vector Index & Knowledge Graph...")
def load_pipeline() -> HybridRAGPipeline:
  return HybridRAGPipeline()


def build_pyvis_html(graph, selected_types, max_nodes, physics_enabled) -> str:
  net = Network(
      height="620px",
      width="100%",
      bgcolor="#0E1117",
      font_color="#FFFFFF",
      directed=True,
  )
  net.toggle_physics(physics_enabled)

  # Filter nodes by selected entity types
  filtered_nodes = [
      (n, attrs)
      for n, attrs in graph.nodes(data=True)
      if attrs.get("type", "Entity") in selected_types
  ]

  # Prioritize most connected nodes if capped
  filtered_nodes.sort(key=lambda item: graph.degree(item[0]), reverse=True)
  kept_node_ids = {n for n, _ in filtered_nodes[:max_nodes]}

  for n, attrs in filtered_nodes[:max_nodes]:
    ntype = attrs.get("type", "Entity")
    color = NODE_COLORS.get(ntype, "#78909C")
    degree = graph.degree(n)
    short_label = n if len(n) <= 28 else n[:25] + "..."
    net.add_node(
        n,
        label=short_label,
        title=f"{n}\nType: {ntype}\nConnections: {degree}",
        color=color,
        size=14 + min(degree * 2, 26),
    )

  for src, tgt, edata in graph.edges(data=True):
    if src in kept_node_ids and tgt in kept_node_ids:
      rel = edata.get("relation", "RELATED_TO")
      net.add_edge(src, tgt, label=rel, title=rel, color="#90A4AE", arrows="to")

  net.set_options(
      """
      var options = {
        "interaction": {"hover": true, "navigationButtons": true},
        "edges": {"font": {"size": 9, "color": "#CFD8DC", "strokeWidth": 0}, "smooth": true},
        "physics": {
          "forceAtlas2Based": {"gravitationalConstant": -60, "springLength": 130},
          "solver": "forceAtlas2Based",
          "stabilization": {"iterations": 120}
        }
      }
      """
  )
  return net.generate_html()


pipeline = load_pipeline()

# ---------------- Sidebar Controls ----------------
with st.sidebar:
  st.header("⚙️ Hybrid Retrieval Controls")
  use_vector = st.toggle("Enable Vector RAG (FAISS)", value=True)
  use_kg = st.toggle("Enable Knowledge Graph", value=True)
  show_sources = st.toggle("Show Retrieved Sources", value=True)

  st.divider()
  st.subheader("Retrieval Depth")
  top_k = st.slider(
      "Top-K Vector Chunks", min_value=1, max_value=8, value=4, step=1
  )
  max_triples = st.slider(
      "Max KG Triples", min_value=2, max_value=20, value=12, step=1
  )

  st.divider()
  st.subheader("📊 Knowledge Base Stats")
  col1, col2 = st.columns(2)
  col1.metric("Vector Chunks", len(pipeline.vector_rag.chunks))
  col2.metric("KG Nodes", pipeline.kg_retriever.graph.number_of_nodes())
  st.metric("KG Edges", pipeline.kg_retriever.graph.number_of_edges())

  st.divider()
  if st.button("🗑️ Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# ---------------- Tabs ----------------
tab_chat, tab_graph = st.tabs(["💬 Hybrid RAG Chat", "🕸️ Knowledge Graph Explorer"])

# ================= TAB 1: CHATBOT =================
with tab_chat:
  if use_vector and use_kg:
    st.info("Mode: **Hybrid RAG** (Vector RAG + Knowledge Graph)")
  elif use_vector:
    st.info("Mode: **Vector RAG Only** (FAISS)")
  elif use_kg:
    st.info("Mode: **Knowledge Graph Only** (NetworkX)")
  else:
    st.warning(
        "Both retrieval engines are disabled. Enable at least one in the sidebar."
    )

  if "messages" not in st.session_state:
    st.session_state.messages = []

  for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
      st.markdown(msg["content"])
      if msg["role"] == "assistant" and show_sources and msg.get("sources"):
        vec_res = msg["sources"]["vector_results"]
        kg_res = msg["sources"]["kg_results"]
        with st.expander(
            f"🔍 Inspect Sources ({len(vec_res)} Vector Chunks, "
            f"{len(kg_res)} KG Triples)"
        ):
          if vec_res:
            st.markdown("#### 📄 Vector RAG Chunks")
            for i, chunk in enumerate(vec_res, start=1):
              st.markdown(
                  f"**{i}. {chunk['title']}** "
                  f"(`{chunk['category']}` | Score: `{chunk['score']}`)"
              )
              st.caption(chunk["text"])
          if kg_res:
            st.markdown("#### 🕸️ Knowledge Graph Triples")
            for t in kg_res:
              st.markdown(
                  f"- **{t['source']}** *[{t['source_type']}]* "
                  f"→ `{t['relation']}` → "
                  f"**{t['target']}** *[{t['target_type']}]*"
              )

  if prompt := st.chat_input(
      "Ask about Tamil Nadu paddy schemes, subsidies, eligibility, or officers..."
  ):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
      st.markdown(prompt)

    with st.chat_message("assistant"):
      with st.spinner("Searching schemes and generating answer..."):
        result = pipeline.query(
            question=prompt,
            use_vector=use_vector,
            use_kg=use_kg,
            top_k=top_k,
            max_triples=max_triples,
        )

      st.markdown(result["answer"])

      if show_sources and (result["vector_results"] or result["kg_results"]):
        vec_res = result["vector_results"]
        kg_res = result["kg_results"]
        with st.expander(
            f"🔍 Inspect Sources ({len(vec_res)} Vector Chunks, "
            f"{len(kg_res)} KG Triples)"
        ):
          if vec_res:
            st.markdown("#### 📄 Vector RAG Chunks")
            for i, chunk in enumerate(vec_res, start=1):
              st.markdown(
                  f"**{i}. {chunk['title']}** "
                  f"(`{chunk['category']}` | Score: `{chunk['score']}`)"
              )
              st.caption(chunk["text"])
          if kg_res:
            st.markdown("#### 🕸️ Knowledge Graph Triples")
            for t in kg_res:
              st.markdown(
                  f"- **{t['source']}** *[{t['source_type']}]* "
                  f"→ `{t['relation']}` → "
                  f"**{t['target']}** *[{t['target_type']}]*"
              )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": {
            "vector_results": result["vector_results"],
            "kg_results": result["kg_results"],
        },
    })

# ================= TAB 2: INTERACTIVE GRAPH =================
with tab_graph:
  st.subheader("Interactive Scheme Knowledge Graph")
  g = pipeline.kg_retriever.graph

  all_types = sorted({attrs.get("type", "Entity") for _, attrs in g.nodes(data=True)})
  ctrl1, ctrl2, ctrl3 = st.columns([3, 1.2, 1])
  with ctrl1:
    selected_types = st.multiselect(
        "Filter Entity Types",
        options=all_types,
        default=all_types,
    )
  with ctrl2:
    max_nodes = st.slider(
        "Max Nodes Displayed",
        min_value=15,
        max_value=max(15, g.number_of_nodes()),
        value=min(80, g.number_of_nodes()),
        step=5,
    )
  with ctrl3:
    physics_enabled = st.toggle("Physics Layout", value=True)

  # Compact color legend
  legend_html = " ".join(
      f"<span style='display:inline-block;margin-right:14px;font-size:0.9rem;'>"
      f"<span style='display:inline-block;width:11px;height:11px;"
      f"border-radius:50%;background:{NODE_COLORS.get(t, '#78909C')};"
      f"margin-right:5px;'></span>{t}</span>"
      for t in all_types
  )
  st.markdown(legend_html, unsafe_allow_html=True)

  if selected_types:
    graph_html = build_pyvis_html(g, selected_types, max_nodes, physics_enabled)
    components.html(graph_html, height=640, scrolling=True)
  else:
    st.warning("Select at least one entity type above to render the graph.")