"""
STEP 2: PROMPT TEMPLATES MASTERY
================================
A prompt template is a reusable blueprint for creating prompts.
Instead of writing the same prompt structure repeatedly with different values,
you create ONE template with placeholders and fill them dynamically.

CONCEPTS COVERED:
1. Creating templates with placeholders {variable}
2. Formatting templates with actual values
3. Understanding template structure
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Load API key from .env file
load_dotenv()

# Initialize LLM connection
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    temperature=0.6,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    max_tokens=150,
)

"""
PART 1: CREATE A TEMPLATE
-------------------------
A template has:
1. input_variables: List of placeholder names that need to be filled
2. template: String with {placeholders} where values will go
"""
# Create a template to explain concepts
explain_template = PromptTemplate(
    input_variables=["concept", "audience", "detail_level"],
    template="Explain {concept} to {audience} at {detail_level} level.",
)

explain_template = PromptTemplate(
    input_variables= ['city_name' , 'visiter' , ]
)

"""
PART 2: FORMAT THE TEMPLATE
---------------------------
.format() replaces {placeholders} with actual values
"""
# Fill the template with specific values
filled_prompt = explain_template.format(
    concept="artificial intelligence", audience="a 10-year-old", detail_level="basic"
)
# Result: "Explain artificial intelligence to a 10-year-old at basic level."

"""
PART 3: USE WITH LLM
--------------------
Send the formatted prompt to the LLM for a response
"""
response = llm.invoke(filled_prompt)

"""
PART 4: SEE RESULTS
-------------------
"""
print("=" * 60)
print("📘 PROMPT TEMPLATE DEMONSTRATION")
print("=" * 60)

print(f"\n🔹 Template created: '{explain_template.template}'")
print(f"🔹 Variables needed: {explain_template.input_variables}")

print(f"\n🔹 Formatted prompt: '{filled_prompt}'")

print(f"\n🔹 LLM Response:\n{response.content}")

"""
PART 5: REUSE WITH DIFFERENT VALUES
------------------------------------
Same template, different values = different prompts
"""
print("\n" + "=" * 60)
print("🔄 REUSING THE SAME TEMPLATE")
print("=" * 60)

# Different values in same template
use_cases = [
    {
        "concept": "blockchain",
        "audience": "a business executive",
        "detail_level": "strategic",
    },
    {
        "concept": "photosynthesis",
        "audience": "a 5th grader",
        "detail_level": "simple",
    },
    {
        "concept": "quantum computing",
        "audience": "a PhD student",
        "detail_level": "advanced",
    },
]

for i, values in enumerate(use_cases, 1):
    prompt = explain_template.format(**values)
    print(f"\n📝 Use Case {i}: {prompt}")

    # Get shorter response for demonstration
    short_response = llm.invoke(prompt + " Answer in 2 sentences max.")
    print(f"💡 Response: {short_response.content[:100]}...")

print("\n" + "=" * 60)
print("✅ STEP 2 MASTERED: You can now create reusable prompt templates!")
print("=" * 60)


