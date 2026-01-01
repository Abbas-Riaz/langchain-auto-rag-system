import os
from dotenv import load_dotenv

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
            max_tokens=200,  # Limit response length
        )

        print("✅ LLM setup complete!")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Try: pip install langchain-openai")
except Exception as e:
    print(f"❌ Setup error: {type(e).__name__}: {e}")
# Every time you need a different name/age, you rewrite the prompt
prompt1 = "Explain cars to John who is 10 years old"
prompt2 = "Explain cars to Sarah who is 8 years old"
prompt3 = "Explain cars to Mike who is 12 years old"
template = "Explain cars to {name} who is {age} years old"
print(f"sending test promt {template}")
response = llm.invoke(template)

print("\n" + "=" * 50)
print("✅ SUCCESS! Response received:")
print("=" * 50)
print(f"\n{response.content}")
