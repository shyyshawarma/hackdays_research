import os
import pymupdf as fitz # FIX: Explicitly import pymupdf and alias as fitz to resolve the AttributeError
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
import json
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
import shutil
import sys

# Load environment variables from .env file
load_dotenv()

# --- Configuration and Utility Functions ---

# Check for API keys before configuration
if not os.getenv("GEMINI_API_KEY") or not os.getenv("GROQ_API_KEY"):
    print("ERROR: Please ensure GEMINI_API_KEY and GROQ_API_KEY are set in your .env file.")
    sys.exit(1)

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"), transport="rest")

def clear_image_folder(folder_path):
    """Clears and recreates the image extraction folder."""
    if os.path.exists(folder_path):
        print(f"Clearing existing folder: {folder_path}")
        shutil.rmtree(folder_path)  
    os.makedirs(folder_path, exist_ok=True)  

def extract_text(pdf_path):
    """Loads PDF and extracts text chunks using Langchain's PyMuPDFLoader."""
    loader = PyMuPDFLoader(pdf_path)
    # Split the document into chunks suitable for RAG and embedding
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = loader.load_and_split(text_splitter)
    # Return a dictionary mapping chunk index (1-based) to content
    return {i + 1: doc.page_content for i, doc in enumerate(docs)}

def extract_images(pdf_path, output_folder):
    """Extracts all images from the PDF using PyMuPDF (fitz)."""
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path) # fitz.open() is now guaranteed to work after the import change
    image_data = {}

    for page_number in range(len(doc)):
        images = doc[page_number].get_images(full=True)
        page_images = []
        
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            if not base_image:
                continue

            image_bytes = base_image["image"]
            # Fallback to PNG if extension is not available
            image_ext = base_image.get("ext", "png") 
            image_filename = os.path.join(output_folder, f"page_{page_number + 1}_img_{img_index + 1}.{image_ext}")
            
            with open(image_filename, "wb") as img_file:
                img_file.write(image_bytes)
            
            page_images.append(image_filename)
        
        # Store paths to extracted images by page number
        if page_images:
            image_data[page_number + 1] = page_images

    return image_data

def send_to_gemini(image_path):
    """Sends an image to Gemini 2.0 Flash for key insight extraction (Multimodal Analysis)."""
    
    # Prompt instructs the model to analyze charts/tables and extract text/patterns
    prompt = "Extract key insights from this image, including any text and meaningful patterns; if it is a table extract and summarize the data in this table and if it is graph analyze this graph and describe the trends, patterns, and key insights. Be concise and focus on the data."

    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        img = Image.open(image_path)
        # Use a list for multimodal input [text_prompt, image_data]
        response = model.generate_content([prompt, img])
        return response.text if response and response.text else "No insightful content extracted from this image."
    except Exception as e:
        # Use a more specific error message for image processing
        return f"Error processing image with Gemini at path {image_path}: {e}"

def process_pdf(pdf_path, image_folder):
    """Coordinates text and image extraction and sends images to Gemini for insights."""
    print("1/3: Extracting text chunks...")
    text_content = extract_text(pdf_path)
    print(f"Extracted {len(text_content)} text chunks.")
    
    print("2/3: Extracting images and analyzing with Gemini (This step may take time)...")
    image_data = extract_images(pdf_path, image_folder)
    
    extracted_data = {}
    
    for page_num, text in text_content.items():
        extracted_data[page_num] = {"text": text, "image_insights": []}
        
        if page_num in image_data:
            for img_path in image_data[page_num]:
                # Get the multimodal insight from Gemini
                insight = send_to_gemini(img_path)
                extracted_data[page_num]["image_insights"].append({"image_path": img_path, "insight": insight})
    
    return extracted_data

# --- RAG Setup and Query Logic ---

def retrieve_and_generate(query, collection, embeddings, llm):
    """Performs retrieval and sends context to the Groq LLM for generation."""
   
    # 1. Embed the user's query
    query_vector = embeddings.embed_query(query)
    
    # 2. Retrieve relevant context from the vector database
    results = collection.query(
        query_embeddings=[query_vector], 
        n_results=3, # Get the top 3 most relevant chunks
        include=['metadatas']
    )
    
    # 3. Compile the retrieved context
    retrieved_text = "\n---\n".join([doc["text"] for doc in results["metadatas"][0]])
    
    # 4. Construct the prompt for the LLM
    prompt = (
        f"You are an expert Q&A system. Use the following context to answer the user query. "
        f"The context includes both raw text and insights extracted from tables/graphs via multimodal analysis. "
        f"If the context does not contain the answer, state that you cannot find the information.\n\n"
        f"--- CONTEXT ---\n{retrieved_text}\n\n"
        f"--- USER QUERY ---\n{query}\n\n"
        f"--- ANSWER ---"
    )

    response = llm.invoke(prompt)
    return response.content



pdf_path = "Not All Pixels Sink.pdf"
image_folder = "extracted_images"
processed_data_file = "processed_data.json"

# Phase 1: Processing (Only run if the processed file doesn't exist)
try:
    if not os.path.exists(processed_data_file):
        clear_image_folder(image_folder) 
        output_data = process_pdf(pdf_path, image_folder)

        with open(processed_data_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4)
        
        print(f"Processing complete! Data saved as {processed_data_file}.")
    else:
        print(f"Found existing {processed_data_file}. Skipping PDF processing.")
        with open(processed_data_file, "r", encoding="utf-8") as f:
            output_data = json.load(f)
            
except Exception as e:
    print(f"FATAL ERROR during PDF processing: {e}")
    sys.exit(1)





chroma_client = chromadb.PersistentClient(path="./chroma_db")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
collection_name = "pdf_rag_multimodal"
collection = chroma_client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})


if collection.count() == 0:
    print(f"Vector collection '{collection_name}' is empty. Starting indexing...")

    for page, content in output_data.items():
        text = content.get("text", "")

        image_insights = " ".join([img["insight"] for img in content.get("image_insights", [])])
        combined_text = text + "\n---\n" + image_insights # Use a separator for clarity in the combined text
        
        if combined_text.strip():

            vector = embeddings.embed_query(combined_text)
            collection.add(
                ids=[str(page)], 
                embeddings=[vector], 
                metadatas=[{"page": page, "text": combined_text}] # Store combined text in metadata for retrieval
            )
            
    print(f"Indexing complete. {collection.count()} chunks available for RAG.")
else:
    print(f"Found existing collection '{collection_name}' with {collection.count()} documents. Ready for RAG.")


llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="openai/gpt-oss-120b")


print("Ask a question about the PDF")
 
while True:
    try:
        query = input('\nEnter your query: ')
        if query.lower() in ('quit', '5'):
            print("Session ended. Goodbye!")
            break
        
        if not query.strip():
            continue
            
        
        
      
        response = retrieve_and_generate(query, collection, embeddings, llm)
        
        
        print(response)
  
        
    except Exception as e:
        print(f"An error occurred during generation: {e}")
        break