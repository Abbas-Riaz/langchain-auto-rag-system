import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

print("🏢 REAL-WORLD RAG IMPLEMENTATION")
print("=" * 60)

# Your document content
context = "China is known for its strong emphasis on artificial intelligence and machine learning, with many of its tech companies focusing on developing and applying AI/ML technologies."

# The question
question = "china companies focuses on what ?"

# 🎯 METHOD 1: Using ChatPromptTemplate (Recommended)
print("\n1️⃣ METHOD 1: ChatPromptTemplate (Production-ready)")
print("-" * 40)

# Define the prompt structure
rag_prompt = ChatPromptTemplate.from_messages(
    [
        # System message - Sets behavior rules
        (
            "system",
            """You are a helpful assistant that answers questions based ONLY on the provided context.
     
RULES:
1. Use ONLY information from the context
2. Do not use any outside knowledge
3. If context doesn't contain answer, say "I cannot answer based on the provided information"
4. Keep answers concise""",
        ),
        # Human message - User input with context
        (
            "human",
            """CONTEXT:
{context}

QUESTION: {question}

Please answer based on the context above:""",
        ),
    ]
)

# Format the messages (creates list of message objects)
messages = rag_prompt.format_messages(context=context, question=question)

# Show what's being sent
print("\n📤 Sending to LLM:")
for msg in messages:
    print(f"\n{msg.type.upper()}:")
    print(f"{msg.content[:150]}...")
print("-" * 40)

# Initialize LLM
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    temperature=0.1,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

# Send messages (not a string!)
response = llm.invoke(messages)

print(f"\n📥 RESPONSE: {response.content}")

# 🎯 METHOD 2: Manual Message Format
print("\n" + "=" * 60)
print("\n2️⃣ METHOD 2: Manual Message Format")
print("-" * 40)

# You can also create messages manually
from langchain_core.messages import HumanMessage, SystemMessage

messages_manual = [
    SystemMessage(content="You answer using ONLY the given context."),
    HumanMessage(content=f"Context: {context}\n\nQuestion: {question}"),
]

response2 = llm.invoke(messages_manual)
print(f"Manual response: {response2.content}")

print("\n" + "=" * 60)
print("✅ REAL-WORLD PATTERN: Always use message format!")
