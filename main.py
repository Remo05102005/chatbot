# main.py

import streamlit as st
import time
from langchain_ollama.llms import OllamaLLM
from langchain_community.chains import RetrievalQA
from vector import retriever

# Page configuration
st.set_page_config(
    page_title="College Policy Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        color: #f0f0f0;
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
    }
    
    .chat-container {
        background: #f8f9fa;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 1rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .bot-message {
        background: white;
        color: #333;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 1rem 0;
        max-width: 80%;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .sidebar-content {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# Header
st.markdown("""
<div class="main-header">
    <h1>🎓 College Policy Assistant</h1>
    <p>Ask questions about college policies and get instant answers from our AI assistant</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 📚 About")
    st.markdown("""
    This AI assistant can help you with questions about:
    - Anti-Ragging Policy
    - Grievance Redressal Policy
    - Hostel Policy
    - Sexual Harassment Policy
    - Student Code of Conduct
    """)
    
    st.markdown("### 🔧 Settings")
    if st.button("🔄 Reset Chat"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("### 💡 Tips")
    st.markdown("""
    - Ask specific questions for better answers
    - Use keywords from the policy documents
    - Try different phrasings if you don't get the answer you need
    """)

# Initialize the model and chain
@st.cache_resource
def initialize_model():
    try:
        # Initialize LLaMA model
        model = OllamaLLM(model="llama3.2")
        
        # Build Retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=model,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True
        )
        return qa_chain
    except Exception as e:
        st.error(f"Error initializing model: {str(e)}")
        return None

# Initialize the model
if st.session_state.qa_chain is None:
    with st.spinner("🤖 Initializing AI model..."):
        st.session_state.qa_chain = initialize_model()

# Main chat interface
if st.session_state.qa_chain is not None:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about college policies..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                try:
                    # Run the RAG chain
                    result = st.session_state.qa_chain({"query": prompt})
                    
                    # Display the answer
                    st.markdown(result['result'])
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": result['result']})
                    
                except Exception as e:
                    st.error(f"Sorry, I encountered an error: {str(e)}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Sorry, I encountered an error: {str(e)}"})

else:
    st.error("❌ Failed to initialize the AI model. Please check your setup and try again.")
    st.markdown("""
    **Troubleshooting:**
    1. Make sure Ollama is running
    2. Ensure the llama3.2 model is installed
    3. Check that all dependencies are properly installed
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Powered by LLaMA 3.2 & Streamlit | College Policy Assistant</p>
</div>
""", unsafe_allow_html=True)
