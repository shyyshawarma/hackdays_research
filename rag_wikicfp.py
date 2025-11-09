import os
import json
from dotenv import load_dotenv
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
TXT_PATH = "wikicfp_page_text.txt"
CHROMA_DB_PATH = "./chroma_wikicfp"
COLLECTION_NAME = "wikicfp_rag"

# --- Load text file ---
if not os.path.exists(TXT_PATH):
    print(f"❌ File not found: {TXT_PATH}")
    exit(1)

with open(TXT_PATH, "r", encoding="utf-8") as f:
    full_text = f.read()

# --- Split text into chunks ---
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_text(full_text)
print(f"✅ Split WikiCFP text into {len(chunks)} chunks")

# --- Initialize Chroma + Embeddings ---
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)

# --- Index text chunks if empty ---
if collection.count() == 0:
    print("🧩 No existing vector data found — indexing...")
    for i, chunk in enumerate(chunks):
        vector = embeddings.embed_query(chunk)
        collection.add(
            ids=[str(i)],
            embeddings=[vector],
            metadatas=[{"chunk_index": i, "text": chunk}]
        )
    print(f"✅ Indexed {collection.count()} text chunks in Chroma.")
else:
    print(f"📚 Loaded existing Chroma collection with {collection.count()} chunks.")

# --- Initialize LLM (Groq) ---
llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="openai/gpt-oss-120b")

# --- Query + Retrieval Function ---
def retrieve_and_generate(query):
    query_vector = embeddings.embed_query(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3,
        include=["metadatas"]
    )

    context = "\n---\n".join([doc["text"] for doc in results["metadatas"][0]])
    prompt = (
        f"You are an assistant that answers questions based on WikiCFP data, i will tell you topic of my paper and u will tell the nearest conference good for it for it.\n"
        f"Use the context below to answer the question.\n"
        f"If the answer is not in the context, say you cannot find it.\n\n"
        f"--- CONTEXT ---\n{context}\n\n"
        f"--- QUESTION ---\n{query}\n\n"
        f"--- ANSWER ---"
    )

    response = llm.invoke(prompt)
    return response.content

# --- Interactive Q&A --- 
print("\n🤖 RAG on WikiCFP text is ready. Type 'quit' to exit.")
while True:
    user_query = input("\nAsk a question: ")
    if user_query.lower() in ["quit", "exit"]:
        print("Goodbye!")
        break
    if not user_query.strip():
        continue
    try:
        answer = retrieve_and_generate(user_query)
        print("\n💬", answer)
    except Exception as e:
        print(f"⚠️ Error during query: {e}")
