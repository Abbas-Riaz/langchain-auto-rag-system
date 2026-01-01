"""
STEP 4: RAG (RETRIEVAL-AUGMENTED GENERATION)
============================================
RAG allows LLMs to access and use your own documents/data when answering questions.

HOW RAG WORKS:
1. Load your documents (text files, PDFs, etc.)
2. Split them into smaller chunks
3. Convert chunks to vectors (mathematical representations)
4. Store vectors in a database
5. When user asks a question:
   a. Convert question to vector
   b. Find most similar document chunks
   c. Pass those chunks + question to LLM
   d. LLM answers using the retrieved information

BENEFITS:
- LLM can access up-to-date information
- Can use private/internal documents
- More accurate than LLM's memory alone
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Load environment variables (API key from .env file)
load_dotenv()

print("🔧 STEP 4: RAG (Retrieval-Augmented Generation)")
print("=" * 60)

# Initialize the LLM
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    temperature=0.6,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    max_tokens=200,
)
print("✅ LLM setup complete")

"""
PHASE 1: LOAD DOCUMENTS
-----------------------
Load your text file(s) into LangChain Document objects.
Each Document has 'page_content' (text) and metadata.
"""
print("\n📄 PHASE 1: Loading documents...")
loader = TextLoader("my_document.txt")  # Load your text file
documents = loader.load()  # Returns list of Document objects

print(f"   Loaded {len(documents)} document(s)")
print(f"   Document length: {len(documents[0].page_content)} characters")
print(f"   Sample content: '{documents[0].page_content[:80]}...'")

"""
PHASE 2: SPLIT INTO CHUNKS
--------------------------
LLMs have token limits. We split large documents into smaller chunks.
CharacterTextSplitter splits by character count with overlap to keep context.
"""
print("\n✂️ PHASE 2: Splitting into chunks...")
text_splitter = CharacterTextSplitter(
    chunk_size=150,  # Maximum characters per chunk
    chunk_overlap=30,  # Characters overlapping between chunks
    separator="\n",  # Prefer splitting at newlines
    length_function=len,  # Function to measure text length
)
chunks = text_splitter.split_documents(documents)

print(f"   Created {len(chunks)} chunks")
print(f"   Chunk sizes: {[len(chunk.page_content) for chunk in chunks[:3]]} chars")

"""
PHASE 3: CREATE EMBEDDINGS & VECTOR STORE
-----------------------------------------
Embeddings convert text to vectors (lists of numbers).
Similar texts have similar vectors.
Chroma is a simple vector database to store and search these vectors.
"""
print("\n🔢 PHASE 3: Creating embeddings and vector store...")

# Initialize embeddings model (converts text → vectors)
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

# Create vector store from chunks
vectorstore = Chroma.from_documents(
    documents=chunks,  # Our text chunks
    embedding=embeddings,  # Embedding model
    persist_directory="./rag_db",  # Optional: save to disk
)

print(f"   Vector store created with {len(chunks)} embeddings")
print(f"   Database saved to: ./rag_db")

"""
PHASE 4: RETRIEVE AND ANSWER
----------------------------
1. User asks a question
2. Convert question to vector
3. Find most similar document chunks
4. Combine chunks + question → LLM
5. LLM answers using retrieved information
"""
print("\n🤔 PHASE 4: Testing RAG with a question...")

# User's question
question = "What is China known for in technology?"

print(f"   Question: '{question}'")

# Step 1: Retrieve relevant chunks
print("\n   🔍 Step 1: Retrieving relevant document chunks...")
retrieved_docs = vectorstore.similarity_search(question, k=2)  # Get top 2 matches

print(f"   Found {len(retrieved_docs)} relevant chunks:")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"\n   Chunk {i}:")
    print(f"   '{doc.page_content[:100]}...'")

# Step 2: Prepare context from retrieved chunks
context = "\n\n".join([doc.page_content for doc in retrieved_docs])

# Step 3: Create prompt with context + question
prompt = f"""Use the following information to answer the question.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

print(f"\n   📝 Step 2: Sending to LLM with {len(context)} chars of context...")

# Step 4: Get answer from LLM
response = llm.invoke(prompt)

"""
PHASE 5: DISPLAY RESULTS
------------------------
Show the RAG-powered answer.
Note how the answer uses specific information from your document.
"""
print("\n" + "=" * 60)
print("📋 RAG RESULTS")
print("=" * 60)
print(f"Question: {question}")
print(f"\nRetrieved {len(retrieved_docs)} document chunks")
print(f"\n🤖 LLM Answer:")
print(response.content)
print("\n" + "=" * 60)
print("✅ STEP 4 COMPLETE: You built a RAG system!")
print("=" * 60)

"""
SUMMARY OF WHAT YOU BUILT:
--------------------------
1. Document Loader → Loads your text file
2. Text Splitter → Splits into manageable chunks
3. Embeddings → Converts text to vectors
4. Vector Store → Stores and searches vectors
5. Retrieval → Finds relevant chunks for a question
6. Generation → LLM answers using retrieved context

This is the foundation of document Q&A systems, chatbots with knowledge, 
and AI that can reference your specific data.
"""
