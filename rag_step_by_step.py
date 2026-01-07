"""
BLOCK 1: INITIAL SETUP & IMPORTS
================================
Purpose: Import necessary libraries and set up environment variables.
This is the foundation - everything depends on these imports working.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
# This securely loads your API key from OPENROUTER_API_KEY=your_key_here
load_dotenv()


"""
BLOCK 2: DOCUMENT LOADING
=========================
Purpose: Read your text file into LangChain Document objects.
Documents are the raw material for your knowledge base.

What happens:
1. TextLoader reads your .txt file
2. Creates Document objects with 'page_content' (text) and 'metadata'
3. Returns a list of Document objects (even if file has one document)
"""

from langchain_community.document_loaders import TextLoader

print("\n📄 BLOCK 2: LOADING DOCUMENT")
print("-" * 50)

# Specify your text file (create knowledge_base.txt with provided content)
file_path = "knowledge_base.txt"

# Check if file exists
if not os.path.exists(file_path):
    print(f"❌ ERROR: File '{file_path}' not found!")
    print("Please create 'knowledge_base.txt' with the provided content.")
    exit()

# Load the document
loader = TextLoader(file_path)
documents = loader.load()  # Returns list of Document objects

print(f"   Number of documents: {len(documents)}")
print(f"   Characters in first document: {len(documents[0].page_content)}")
# Show a preview


"""
BLOCK 3: TEXT SPLITTING
=======================
Purpose: Break large documents into smaller, overlapping chunks.
Why chunking is necessary:
1. LLMs have token limits (e.g., 4096 tokens max)
2. We need to retrieve only relevant sections, not entire document
3. Overlap maintains context between chunks

Parameters explained:
- chunk_size: Max characters per chunk (adjust based on your content)
- chunk_overlap: Characters overlapping between chunks (preserves context)
- separator: Where to prefer splitting ("\n" keeps paragraphs together)
"""

from langchain_text_splitters import CharacterTextSplitter

print("\n✂️ BLOCK 3: SPLITTING INTO CHUNKS")
print("-" * 50)

# Create text splitter with configuration
text_splitter = CharacterTextSplitter(
    chunk_size=300,  # Maximum 300 characters per chunk
    chunk_overlap=50,  # 50 characters overlap between chunks  for better answering like Chunk 1: "LangChain helps build"Chunk 2: "build AI applications"
    separator="\n",  # Prefer splitting at newlines (keeps paragraphs intact)
    length_function=len,  # Use Python's len() to count characters
    is_separator_regex=False,  # separator is literal string, not regex
)

# Split the documents
chunks = text_splitter.split_documents(documents)

print(f"✅ Splitting complete")
print(f"📊 Chunk statistics:")
print(f"   Total chunks created: {len(chunks)}")
print(
    f"   Average chunk size: {sum(len(chunk.page_content) for chunk in chunks) // len(chunks)} characters"
)

# Display sample chunks
print(f"\n📋 SAMPLE CHUNKS (first 3):")
for i, chunk in enumerate(chunks[:3], 1):
    print(f"\nChunk {i} ({len(chunk.page_content)} chars):")
    print("-" * 30)
    print(chunk.page_content)
    print(f"Metadata: {chunk.metadata}")

"""
BLOCK 4: EMBEDDINGS MODEL SETUP
===============================
Purpose: Initialize the model that converts text → vectors (embeddings).

What are embeddings?
- Numerical representations of text (lists of numbers)
- Similar texts have similar vectors
- Allows mathematical comparison of text similarity

OpenAIEmbeddings configuration:
- Uses OpenRouter API (not OpenAI directly)
- text-embedding-ada-002: Efficient embedding model
- Each embedding: 1536-dimensional vector
"""

from langchain_openai import OpenAIEmbeddings

print("\n🔢 BLOCK 4: SETTING UP EMBEDDINGS MODEL")
print("-" * 50)

# Initialize embeddings model
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),  # From .env file
    openai_api_base="https://openrouter.ai/api/v1",  # OpenRouter endpoint
    model="text-embedding-ada-002",  # Embedding model
)

print("✅ Embeddings model initialized")
print("📊 Model details:")
print(f"   Model name: text-embedding-ada-002")
print(f"   API endpoint: https://openrouter.ai/api/v1")
print(f"   Vector dimensions: 1536 (fixed for this model)")

# Test embeddings on a small sample
test_text = "Artificial Intelligence"
print(f"\n🧪 Testing embeddings with: '{test_text}'")

try:
    # Create embedding vector
    test_embedding = embeddings.embed_query(test_text)

    print(f"✅ Embedding created successfully")
    print(f"📏 Vector length: {len(test_embedding)} numbers")
    print(f"🔢 First 5 values: {test_embedding[:5]}")
    print(f"📐 Vector magnitude: {sum(x*x for x in test_embedding)**0.5:.2f}")

    # Show what embedding represents
    print(f"\n🎯 Understanding embeddings:")
    print("- Text: 'Artificial Intelligence'")
    print("- Becomes: [{:.3f}, {:.3f}, {:.3f}, ...]".format(*test_embedding[:3]))
    print("- 1536 numbers representing semantic meaning")

except Exception as e:
    print(f"❌ Error creating embedding: {e}")
    print("Check your API key and OpenRouter credits")

print(f"\n🎯 What we have now:")
print("- Embeddings model ready to convert text → vectors")
print("- Can create 1536-dimensional vectors from any text")
print("-" * 50)


"""
BLOCK 5: VECTOR DATABASE CREATION
=================================
Purpose: Store chunk embeddings in a searchable database.

What happens:
1. Convert each text chunk → embedding vector
2. Store (chunk_text, embedding_vector, metadata) in database
3. Enable similarity search

ChromaDB features:
- Local vector database (no external service needed)
- Fast similarity search
- Persists to disk for reuse
"""

from langchain_community.vectorstores import Chroma

print("\n💾 BLOCK 5: CREATING VECTOR DATABASE")
print("-" * 50)

# Create vector database from chunks
print("Converting chunks to embeddings and storing in database...")

vectorstore = Chroma.from_documents(
    documents=chunks,  # Our text chunks
    embedding=embeddings,  # Embedding model from Block 4
    persist_directory="./rag_vector_db",  # Save to this folder
)

print("✅ Vector database created successfully")
print(f"📊 Database statistics:")
print(f"   Number of embeddings stored: {vectorstore._collection.count()}")
print(f"   Storage location: ./rag_vector_db/")
print(f"   Chunk count matches: {len(chunks) == vectorstore._collection.count()}")

# What's actually stored in the database?
print(f"\n🔍 Inside the vector database:")
print("- Each entry contains:")
print("  1. Text chunk (the original text)")
print("  2. Embedding vector (1536 numbers)")
print("  3. Metadata (source file, chunk position)")
print("  4. Unique ID")

# Test that database can be queried
print(f"\n🧪 Testing database query...")
sample_query = "technology"
results = vectorstore.similarity_search(sample_query, k=1)

if results:
    print(f"✅ Query successful")
    print(f"   Query: '{sample_query}'")
    print(f"   Top result: '{results[0].page_content[:80]}...'")
else:
    print(f"❌ Query failed")

print(f"\n🎯 What we have now:")
print("- Searchable vector database of our document chunks")
print("- Can find semantically similar text to any query")
print("- Database saved to disk for future use")
print("-" * 50)

