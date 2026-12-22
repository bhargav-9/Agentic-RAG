import os
import time
import streamlit as st
import tempfile
import pandas as pd
from dotenv import load_dotenv

# Load core RAG system classes
from rag_system import DocumentParser, VectorStore

# Set page configuration
st.set_page_config(
    page_title="RAG Comparison Dashboard",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Application CSS for custom styling (fixing dark mode text readability bugs)
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #3B82F6, #10B981, #60A5FA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
    }
    .status-approved {
        background-color: #064E3B; /* Dark green */
        color: #D1FAE5;            /* Light green text */
        padding: 12px;
        border-radius: 6px;
        font-weight: bold;
        border-left: 5px solid #10B981;
        margin-bottom: 10px;
    }
    .status-rejected {
        background-color: #7F1D1D; /* Dark red */
        color: #FEE2E2;            /* Light red text */
        padding: 12px;
        border-radius: 6px;
        font-weight: bold;
        border-left: 5px solid #EF4444;
        margin-bottom: 10px;
    }
    .query-list {
        background-color: #1E3A8A; /* Dark blue background */
        border-left: 4px solid #3B82F6;
        padding: 10px;
        color: #F9FAFB;            /* White text */
        border-radius: 4px;
        margin-bottom: 10px;
    }
    .card {
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 15px;
        background-color: #111827; /* Dark background */
        color: #F9FAFB;            /* White text */
        box-shadow: 0 1px 3px rgba(0,0,0,0.2);
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to initialize or get VectorStore
def get_vector_store():
    load_dotenv()
    groq_key = st.session_state.get("groq_key", os.getenv("GROQ_API_KEY", ""))
    pinecone_key = st.session_state.get("pinecone_key", os.getenv("PINECONE_API_KEY", ""))
    pinecone_index = st.session_state.get("pinecone_index", os.getenv("PINECONE_INDEX_NAME", ""))
    mode = st.session_state.get("vector_mode", "Local In-Memory Fallback")
    generation_model = st.session_state.get("generation_model")
    
    use_pinecone = (mode == "Pinecone Index") and bool(pinecone_key and pinecone_index)
    store_key = f"store_{use_pinecone}_{groq_key}_{pinecone_key}_{pinecone_index}_{generation_model}"
    
    if "store_cache" not in st.session_state or st.session_state.get("current_store_key") != store_key:
        if not groq_key:
            return None
            
        store = VectorStore(
            use_pinecone=use_pinecone,
            pinecone_api_key=pinecone_key,
            index_name=pinecone_index,
            groq_api_key=groq_key,
            generation_model=generation_model
        )
        st.session_state.store_cache = store
        st.session_state.current_store_key = store_key
        
    return st.session_state.store_cache

# Main UI layout
st.markdown("<h1 class='main-title'>⚖️ RAG Comparison Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Quantifying and comparing standard Vanilla RAG vs. Self-Correcting Agentic RAG using same dataset and models.</p>", unsafe_allow_html=True)

# Load current keys from env
load_dotenv()
env_groq_key = os.getenv("GROQ_API_KEY", "")
env_pinecone_key = os.getenv("PINECONE_API_KEY", "")
env_pinecone_index = os.getenv("PINECONE_INDEX_NAME", "")

# Sidebar configuration
with st.sidebar:
    st.header("🔑 Credentials & Settings")
    
    groq_key = st.text_input(
        "GROQ_API_KEY",
        value=st.session_state.get("groq_key", env_groq_key),
        type="password"
    )
    st.session_state.groq_key = groq_key
        
    # Collapsible Model Customizations
    with st.expander("🛠️ Customize LLM Model (Optional)"):
        def_gen = "openai/gpt-oss-120b"
        gen_model = st.text_input(
            "Generation Model", 
            value=st.session_state.get("generation_model", def_gen)
        )
        st.session_state.generation_model = gen_model
        
    st.markdown("---")
    
    mode_selection = st.radio(
        "Vector Database Mode",
        options=["Local In-Memory Fallback", "Pinecone Index"],
        index=1 if (st.session_state.get("vector_mode") == "Pinecone Index" or (env_pinecone_key and env_pinecone_index)) else 0
    )
    st.session_state.vector_mode = mode_selection
    
    pinecone_key_input = st.text_input(
        "PINECONE_API_KEY",
        value=st.session_state.get("pinecone_key", env_pinecone_key),
        type="password",
        disabled=(mode_selection == "Local In-Memory Fallback")
    )
    st.session_state.pinecone_key = pinecone_key_input
    
    pinecone_index_input = st.text_input(
        "PINECONE_INDEX_NAME",
        value=st.session_state.get("pinecone_index", env_pinecone_index),
        disabled=(mode_selection == "Local In-Memory Fallback")
    )
    st.session_state.pinecone_index = pinecone_index_input

    st.markdown("---")
    st.header("📊 Vector Index Status")
    
    store = get_vector_store()
    
    if store is None:
        st.warning("Please provide a valid GROQ_API_KEY to start.")
        chunks_count = 0
    else:
        try:
            chunks_count, doc_ids = store.index_summary()
        except Exception as e:
            st.error(f"Could not read the index: {e}")
            chunks_count, doc_ids = 0, []
        if store.use_pinecone:
            st.success("🟢 Mode: Connected to Pinecone Index")
        else:
            if getattr(store, "pinecone_error", None):
                st.error(f"❌ Pinecone connection failed:\n`{store.pinecone_error}`")
                st.warning("⚠️ Using Local In-Memory Fallback")
            else:
                st.info("🔵 Mode: Local In-Memory Store")
            
        st.metric("Indexed Chunks", chunks_count)
        
        if store.use_pinecone:
            st.caption("Pinecone applies uploads in the background, so new chunks can take a few seconds to show up here.")
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()

        if chunks_count > 0:
            st.markdown("**Indexed Documents:**")
            for doc in doc_ids:
                st.markdown(f"- `{doc}`")
                
            st.markdown("---")
            confirm_reset = st.checkbox("Confirm database wipe")
            if confirm_reset:
                if st.button("🔥 Purge All Chunks", type="primary", use_container_width=True):
                    with st.spinner("Purging database..."):
                        try:
                            store.reset_index()
                            st.success("Database wiped successfully!")
                            time.sleep(1)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to wipe index: {e}")
        else:
            st.info("No documents ingested yet.")

# Main app tabs
tab_query, tab_ingest = st.tabs(["💬 Comparative Search", "📤 Upload & Ingest"])

# --- TAB: UPLOAD & INGEST ---
with tab_ingest:
    st.header("Upload PDF/DOCX Documents")
    st.write("Upload files to extract, chunk, and index their text content.")
    
    uploaded_files = st.file_uploader(
        "Select Files", 
        type=["pdf", "docx"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if store is None:
            st.error("Please enter a valid GROQ_API_KEY in the sidebar before ingesting files.")
        else:
            if st.button("Index Selected Files", type="primary"):
                parsed_docs = []
                with st.spinner("Extracting text and generating embeddings..."):
                    for uploaded_file in uploaded_files:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                            tmp_file.write(uploaded_file.read())
                            tmp_filepath = tmp_file.name
                        
                        try:
                            parsed = DocumentParser.parse_file(tmp_filepath)
                            if parsed:
                                parsed["doc_id"] = uploaded_file.name
                                parsed_docs.append(parsed)
                        finally:
                            os.remove(tmp_filepath)
                            
                    if parsed_docs:
                        try:
                            store.add_documents(parsed_docs)
                            st.success(f"Successfully ingested {len(parsed_docs)} documents! The index is updated.")
                            if store.use_pinecone:
                                time.sleep(3)  # Give Pinecone a moment to apply the upload before the sidebar re-reads it
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Ingestion failed: {e}\n\nPlease check your Pinecone settings or connection.")
                    else:
                        st.error("Could not parse text from selected files.")

# --- TAB: QUERY & COMPARISON ---
with tab_query:
    st.header("Compare RAG Systems")
    st.write("Select a search mode, enter your query, and view the quantification comparison matrices.")
    
    # RAG selection mode
    rag_mode = st.radio(
        "Choose RAG Engine Mode",
        options=["Compare Both Side-by-Side (Recommended)", "Vanilla RAG Only", "Agentic RAG Only"],
        horizontal=True
    )
    
    query_input = st.text_input("Ask a question about your indexed documents:", placeholder="e.g. What is the key information about...?")
    max_iter = st.slider("Max Agentic Iterations", min_value=1, max_value=5, value=3)
    
    if st.button("Execute Search", type="primary"):
        if not query_input.strip():
            st.warning("Please type a question.")
        elif store is None:
            st.error("Please provide a valid GROQ_API_KEY in the sidebar.")
        elif chunks_count == 0:
            st.warning("The vector index is empty. Please index some documents first.")
        else:
            v_res = None
            a_res = None
            
            # --- RUN VANILLA RAG ---
            if "Vanilla" in rag_mode or "Compare" in rag_mode:
                with st.spinner("Running Vanilla RAG pipeline..."):
                    v_res = store.query_vanilla(query_input)
                    
            # --- RUN AGENTIC RAG ---
            if "Agentic" in rag_mode or "Compare" in rag_mode:
                with st.spinner("Running Agentic RAG pipeline..."):
                    a_res = store.query(query_input, max_iterations=max_iter)
            
            # --- DISPLAY SIDE-BY-SIDE COMPARISON ---
            if rag_mode == "Compare Both Side-by-Side (Recommended)":
                st.subheader("📊 Side-by-Side Evaluation & Answers")
                
                col_vanilla, col_agentic = st.columns(2)
                
                with col_vanilla:
                    st.markdown("### 🟦 Vanilla RAG")
                    vm = v_res["metrics"]
                    
                    # Performance indicators
                    v_col1, v_col2 = st.columns(2)
                    v_col1.metric("Latency", f"{vm['total_latency_seconds']}s")
                    v_col2.metric("LLM API Calls", vm["llm_call_count"])
                    
                    v_col3, v_col4 = st.columns(2)
                    v_col3.metric("Context Size", f"{vm['context_word_count']} words")
                    v_col4.metric("Avg Chunk RRF", f"{vm['avg_candidate_rrf_score']:.4f}")
                    
                    # RAG Triad Indicators
                    v_tri1, v_tri2, v_tri3 = st.columns(3)
                    v_tri1.metric("Context Recall", f"{vm.get('context_recall', 0.0) * 100:.1f}%")
                    v_tri2.metric("Context Precision", f"{vm.get('context_precision', 0.0) * 100:.1f}%")
                    v_tri3.metric("Context Relevancy", f"{vm.get('context_relevancy', 0.0) * 100:.1f}%")
                    
                    # Judge status
                    if v_res["judge_correct"]:
                        st.markdown("<div class='status-approved'>✅ EVALUATION: Passed Judge approval.</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='status-rejected'>❌ EVALUATION: Rejected by Judge.<br/>Critique: {v_res['judge_critique']}</div>", unsafe_allow_html=True)
                    
                    # Answer
                    st.markdown("<div class='card'><b>Answer:</b><br/>" + v_res["answer"].replace("\n", "<br/>") + "</div>", unsafe_allow_html=True)
                    
                with col_agentic:
                    st.markdown("### 🟩 Agentic RAG")
                    am = a_res["metrics"]
                    
                    # Performance indicators
                    a_col1, a_col2 = st.columns(2)
                    a_col1.metric("Latency", f"{am['total_latency_seconds']}s")
                    a_col2.metric("LLM API Calls", am["llm_call_count"])
                    
                    a_col3, a_col4 = st.columns(2)
                    a_col3.metric("Context Size", f"{am['context_word_count']} words")
                    a_col4.metric("Avg Chunk RRF", f"{am['avg_candidate_rrf_score']:.4f}")
                    
                    # RAG Triad Indicators
                    a_tri1, a_tri2, a_tri3 = st.columns(3)
                    a_tri1.metric("Context Recall", f"{am.get('context_recall', 0.0) * 100:.1f}%")
                    a_tri2.metric("Context Precision", f"{am.get('context_precision', 0.0) * 100:.1f}%")
                    a_tri3.metric("Context Relevancy", f"{am.get('context_relevancy', 0.0) * 100:.1f}%")
                    
                    # Judge status
                    if a_res["status"] == "approved":
                        st.markdown(f"<div class='status-approved'>✅ EVALUATION: Approved by Judge (in {a_res['iterations']} iterations).</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='status-rejected'>❌ EVALUATION: Max iterations reached without approval.<br/>Last critique: {a_res['attempts'][-1]['critique'] if a_res['attempts'] else 'N/A'}</div>", unsafe_allow_html=True)
                    
                    # Answer
                    st.markdown("<div class='card'><b>Answer:</b><br/>" + a_res["answer"].replace("\n", "<br/>") + "</div>", unsafe_allow_html=True)
                
                # --- QUANTIFICATION MATRIX TABLE ---
                st.markdown("---")
                st.subheader("📈 Quantification Comparison Matrix")
                
                comp_df = pd.DataFrame({
                    "System Metric": [
                        "Overall Verdict",
                        "Context Recall (Info Coverage)",
                        "Context Precision (Rank Relevance)",
                        "Context Relevancy (Noise Filtering)",
                        "End-to-End Latency",
                        "LLM API Call Count",
                        "Context Word Count",
                        "Context Character Count",
                        "Avg Chunk Retrieval Score (RRF)"
                    ],
                    "Vanilla RAG": [
                        "PASSED ✅" if v_res["judge_correct"] else "REJECTED ❌",
                        f"{vm.get('context_recall', 0.0) * 100:.1f}%",
                        f"{vm.get('context_precision', 0.0) * 100:.1f}%",
                        f"{vm.get('context_relevancy', 0.0) * 100:.1f}%",
                        f"{vm['total_latency_seconds']} seconds",
                        f"{vm['llm_call_count']} calls",
                        f"{vm['context_word_count']} words",
                        f"{vm['context_char_count']} chars",
                        f"{vm['avg_candidate_rrf_score']:.4f}"
                    ],
                    "Agentic RAG": [
                        "PASSED ✅" if a_res["status"] == "approved" else "REJECTED ❌",
                        f"{am.get('context_recall', 0.0) * 100:.1f}%",
                        f"{am.get('context_precision', 0.0) * 100:.1f}%",
                        f"{am.get('context_relevancy', 0.0) * 100:.1f}%",
                        f"{am['total_latency_seconds']} seconds",
                        f"{am['llm_call_count']} calls",
                        f"{am['context_word_count']} words",
                        f"{am['context_char_count']} chars",
                        f"{am['avg_candidate_rrf_score']:.4f}"
                    ]
                })
                st.table(comp_df.set_index("System Metric"))
                
                # Expanders for detailed trace
                with st.expander("🔍 View Agentic RAG Step-by-Step Execution Trace"):
                    for entry in a_res.get("trace", []):
                        iter_num = entry["iteration"]
                        is_correct = entry["is_correct"]
                        st.markdown(f"**🔄 Iteration {iter_num} - Verdict: {'Approved' if is_correct else 'Rejected'}**")
                        st.markdown(f"**Stage Timings:** Retrieval: `{entry['timings']['retrieval_seconds']}s` | Generation: `{entry['timings']['generation_seconds']}s` | Judge: `{entry['timings']['judge_seconds']}s` | Total: `{entry['timings']['iteration_seconds']}s`")
                        st.markdown("**Query Extensions:**")
                        queries_html = "".join([f"<li><code>{q}</code></li>" for q in entry["queries"]])
                        st.markdown(f"<div class='query-list'><ul>{queries_html}</ul></div>", unsafe_allow_html=True)
                        st.text_area(f"Retrieved Context (Iter {iter_num})", entry["context"], height=100)
                        st.markdown("**Generated Answer Preview:**")
                        st.write(entry["answer"])
                        if not is_correct:
                            st.error(f"Judge Critique: {entry['critique']}")
                        st.markdown("---")

            # --- DISPLAY VANILLA RAG ONLY ---
            elif rag_mode == "Vanilla RAG Only":
                st.subheader("💡 Vanilla RAG Result")
                st.info(v_res["answer"])
                
                # Metrics
                st.markdown("### 📊 Metrics")
                vm = v_res["metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Latency", f"{vm['total_latency_seconds']}s")
                c2.metric("LLM API Calls", vm["llm_call_count"])
                c3.metric("Context Size", f"{vm['context_word_count']} words")
                c4.metric("Avg Chunk RRF", f"{vm['avg_candidate_rrf_score']:.4f}")
                
                # RAG Triad Indicators
                st.markdown("### 🎯 RAG Triad Quality Scores")
                ct1, ct2, ct3 = st.columns(3)
                ct1.metric("Context Recall", f"{vm.get('context_recall', 0.0) * 100:.1f}%")
                ct2.metric("Context Precision", f"{vm.get('context_precision', 0.0) * 100:.1f}%")
                ct3.metric("Context Relevancy", f"{vm.get('context_relevancy', 0.0) * 100:.1f}%")
                
                if v_res["judge_correct"]:
                    st.success("✅ Judge Verdict: Answer approved (correct & complete).")
                else:
                    st.error(f"❌ Judge Verdict: Answer rejected.\n\nCritique: {v_res['judge_critique']}")

            # --- DISPLAY AGENTIC RAG ONLY ---
            elif rag_mode == "Agentic RAG Only":
                st.subheader("💡 Agentic RAG Result")
                st.info(a_res["answer"])
                
                # Metrics
                st.markdown("### 📊 Metrics")
                am = a_res["metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Latency", f"{am['total_latency_seconds']}s")
                c2.metric("LLM API Calls", am["llm_call_count"])
                c3.metric("Context Size", f"{am['context_word_count']} words")
                c4.metric("Avg Chunk RRF", f"{am['avg_candidate_rrf_score']:.4f}")
                
                # RAG Triad Indicators
                st.markdown("### 🎯 RAG Triad Quality Scores")
                ct1, ct2, ct3 = st.columns(3)
                ct1.metric("Context Recall", f"{am.get('context_recall', 0.0) * 100:.1f}%")
                ct2.metric("Context Precision", f"{am.get('context_precision', 0.0) * 100:.1f}%")
                ct3.metric("Context Relevancy", f"{am.get('context_relevancy', 0.0) * 100:.1f}%")
                
                if a_res["status"] == "approved":
                    st.success(f"✅ Approved by Judge in {a_res['iterations']} iterations.")
                else:
                    st.error(f"❌ Max iterations reached without approval. Last critique: {a_res['attempts'][-1]['critique'] if a_res['attempts'] else 'N/A'}")
                
                st.markdown("---")
                st.subheader("🔍 Execution Trace")
                for entry in a_res.get("trace", []):
                    iter_num = entry["iteration"]
                    is_correct = entry["is_correct"]
                    with st.expander(f"🔄 Iteration {iter_num} - Verdict: {'Approved' if is_correct else 'Rejected'}", expanded=(iter_num == a_res['iterations'])):
                        st.markdown(f"**Stage Timings:** Retrieval: `{entry['timings']['retrieval_seconds']}s` | Generation: `{entry['timings']['generation_seconds']}s` | Judge: `{entry['timings']['judge_seconds']}s` | Total: `{entry['timings']['iteration_seconds']}s`")
                        st.markdown("**Query Extensions:**")
                        st.write(entry["queries"])
                        st.text_area("Retrieved Context", entry["context"], height=150, key=f"single_context_{iter_num}")
                        st.markdown("**Generated Answer:**")
                        st.write(entry["answer"])
                        if not is_correct:
                            st.markdown(f"<div class='status-rejected'>❌ Critique:<br/>{entry['critique']}</div>", unsafe_allow_html=True)
