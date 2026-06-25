import streamlit as st
from dotenv import load_dotenv
from rag import ZyroRAG

# ---------------------------------
# Load Environment Variables
# ---------------------------------
load_dotenv()

# ---------------------------------
# Streamlit Configuration
# ---------------------------------
st.set_page_config(
    page_title="💼 Zyro Dynamics HR Help Desk",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# Sidebar
# ---------------------------------
with st.sidebar:

    st.title("💼 Zyro HR Assistant")

    st.success("✅ HR Documents Loaded")
    st.success("✅ FAISS Vector Database")
    st.success("✅ Groq Connected")

    st.divider()

    st.subheader("Model")
    st.code("llama-3.3-70b-versatile")

    st.subheader("Embeddings")
    st.code("BAAI/bge-small-en-v1.5")

    st.subheader("Vector Store")
    st.code("FAISS")

    st.divider()

    st.info(
        "This chatbot answers questions only from the "
        "official Zyro Dynamics HR policy documents."
    )

# ---------------------------------
# Main Title
# ---------------------------------

st.title("💼 Zyro Dynamics HR Help Desk")

st.markdown("""
Welcome! 👋

Ask questions about:

- 📅 Leave Policy
- 🏠 Work From Home
- 💰 Compensation & Benefits
- 📈 Performance Reviews
- ✈️ Travel & Expense
- 🔐 IT & Data Security
- 👥 Employee Handbook
- 📋 Code of Conduct

""")

st.divider()

# ---------------------------------
# Load RAG Pipeline
# ---------------------------------

@st.cache_resource
def load_bot():
    return ZyroRAG()

bot = load_bot()

# ---------------------------------
# Chat History
# ---------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------
# Chat Input
# ---------------------------------

question = st.chat_input("💬 Ask your HR question...")

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner("Searching HR policies..."):

        answer, docs = bot.ask(question)

    with st.chat_message("assistant"):

        st.markdown(answer)

        if docs:

            with st.expander("📄 Source Documents"):

                shown = set()

                for doc in docs:

                    filename = doc.metadata.get(
                        "source",
                        "Unknown"
                    ).split("\\")[-1]

                    page = doc.metadata.get(
                        "page",
                        0
                    ) + 1

                    key = (filename, page)

                    if key not in shown:
                        shown.add(key)

                        st.info(
                            f"📄 **{filename}** — Page {page}"
                        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# ---------------------------------
# Footer
# ---------------------------------

st.divider()

st.caption(
    "Built with ❤️ using Streamlit • LangChain • FAISS • HuggingFace • Groq"
)