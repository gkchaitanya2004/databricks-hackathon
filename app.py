import streamlit as st
import os
from langchain_databricks import DatabricksVectorSearch, DatabricksEmbeddings, ChatDatabricks
from langchain.chains import RetrievalQA

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Nyaya Sanchari | A Legal Guide",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- 2. System Initialization ---
@st.cache_resource(show_spinner="Initializing Databricks RAG Pipeline...")
def init_system():
    embeddings = DatabricksEmbeddings(endpoint="databricks-bge-large-en")
    
    vector_store = DatabricksVectorSearch(
        endpoint="rag_endpoint",
        index_name="workspace.default.legal_docs_index",
        embedding=embeddings,
        text_column="text"
    )
    
    llm = ChatDatabricks(endpoint="databricks-meta-llama-3-3-70b-instruct")
    
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
    )
    return rag_chain

rag_chain = init_system()

# --- 3. Sidebar ---
with st.sidebar:
    st.markdown("## 🏛️ System Status")
    st.success("🟢 Databricks Llama-3.3-70B")
    st.success("🟢 LangChain Vector Search")
    st.info("📚 Index: `legal_docs_index`")
    st.markdown("---")
    st.caption("Ask any question about BNS (Bharatiya Nyaya Sanhita). The AI retrieves relevant sections and drafts a response.")

# --- 4. Main UI ---
st.title("⚖️ Nyaya Sanchari")
st.markdown("*BNS Legal Guide powered by Databricks & LangChain*")
st.divider()

# --- 5. User Input ---
st.markdown("### 🔍 Ask a Legal Question")
text_prompt = st.chat_input("Type your question about BNS...")

# --- 6. Processing ---
if text_prompt:
    with st.status("🚀 Searching BNS Knowledge Base...", expanded=True) as status:
        try:
            st.write(f"📝 **Query:** {text_prompt}")
            st.write("🔍 Retrieving relevant BNS sections...")
            
            response = rag_chain.invoke({
                "query": f"Based ONLY on the retrieved BNS text, answer this: {text_prompt}"
            })
            
            english_answer = response["result"]
            status.update(label="✅ Answer Ready", state="complete", expanded=False)

            # --- 7. Output ---
            st.success("### 📋 BNS Legal Answer")
            st.markdown(english_answer)

            with st.expander("📄 View Source Documents from Databricks"):
                for i, doc in enumerate(response.get("source_documents", [])):
                    st.markdown(f"**Source {i+1}:**")
                    st.caption(doc.page_content)
                    st.divider()

        except Exception as e:
            status.update(label="🛑 Error", state="error", expanded=True)
            st.error(f"Error: {str(e)}")