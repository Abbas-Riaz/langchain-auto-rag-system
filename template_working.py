import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
# if api_key:
#     print(f"✅ API key loaded successfully (first 10 chars: {api_key[:10]}...)")
# else:
#     print("❌ API key not found. Check your .env file")
print(f"Api key loaded : { 'yes' if api_key else 'no'}")


try:
    print("🔧 Step 2: Importing LangChain modules...")
    from langchain_openai import ChatOpenAI

    print("🔧 Step 3: Setting up the LLM connection...")
    for temp, label in [
        (0.2, "Low Temp (Textbook)"),
        (0.6, "Medium Temp (Friendly Teacher)"),
        (0.9, "High Temp (Storyteller)"),
    ]:
        # Initialize with OpenRouter configuration
        llm = ChatOpenAI(
            model="openai/gpt-oss-120b",  # OpenRouter format
            temperature=0.4,  # Controls randomness (0=deterministic, 1=creative)
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            max_tokens=20000,  # Limit response length
        )

        print("✅ LLM setup complete!")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Try: pip install langchain-openai")
except Exception as e:
    print(f"❌ Setup error: {type(e).__name__}: {e}")
# Every time you need a different name/age, you rewrite the prompt

# 🎯 PART 2: Template with multiple variables
print("\n📝 Creating multi-variable template...")

explain_template = PromptTemplate(
    input_variables=["topic", "audience", "length"],
    template="Explain {topic} to {audience} in {length} words or less.",
)

print(f"Template: {explain_template.template}")
print(f"Variables: {explain_template.input_variables}")

# Test with different values
test_cases = [
    {"topic": "gravity", "audience": "a child", "length": "50"},
    {"topic": "blockchain", "audience": "a business person", "length": "100"},
    {"topic": "machine learning", "audience": "a programmer", "length": "75"},
]

print("\n🧪 Testing with different values:")
for i, case in enumerate(test_cases, 1):
    formatted = explain_template.format(**case)
    print(f"\nTest {i}: '{formatted}'")

    response = llm.invoke(formatted)
    print(f"Response: {response.content}...")

print("\n" + "=" * 50)
print("✅ STEP 2 COMPLETE: Prompt Templates working!")
