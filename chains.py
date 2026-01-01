import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain

"""
STEP 3: CHAINS - AUTOMATING LLM WORKFLOWS
=========================================
A Chain connects a PromptTemplate to an LLM, automating the process of:
1. Formatting the template with input values
2. Sending the formatted prompt to the LLM
3. Extracting and returning the response

Instead of manually formatting and calling the LLM separately,
a Chain handles everything in one call.

Key Concept: Chain = Template + LLM connection
"""

# Load environment variables (API key from .env file)
load_dotenv()

print("🔧 STEP 3: Chains - Connecting Multiple Steps")
print("=" * 50)

# Initialize the LLM connection
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    temperature=0.6,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    max_tokens=200,
)
print("✅ LLM setup complete")

# Create a PromptTemplate with placeholders for dynamic content
# review_template = PromptTemplate(
#     input_variables=["product", "feature"],  # These are the variables to fill
#     template="Write a short review of {product} focusing on its {feature}.",
# )

review_template = PromptTemplate(
    input_variables=["place", "people"],
    template="a cachy lines on a {place} how it is for {people}",
)
print(f"\n📝 Template created: '{review_template.template}'")
print(f"   Variables needed: {review_template.input_variables}")

"""
CREATING THE CHAIN:
-------------------
LLMChain connects the template to the LLM. When you run the chain:
1. It takes your input values (product, feature)
2. Formats the template with those values
3. Sends the formatted prompt to the LLM
4. Returns the LLM's response
# """
# review_chain = LLMChain(
#     llm=llm,  # The LLM to use
#     prompt=review_template,  # The template to format
#     verbose=True,  # Shows step-by-step execution
# )

review_chain_2 = LLMChain(
    llm=llm,
    prompt=review_template,
    verbose=True,
)
print("✅ Chain created: Connects template → LLM")

"""
RUNNING THE CHAIN:
------------------
.invoke() runs the entire workflow:
1. Input values fill the template placeholders
2. Formatted prompt goes to LLM
3. LLM response is returned
"""
print("\n🚀 Running the chain...")
result = review_chain_2.invoke({"place": "china", "people": "AI-ML_developers"})


"""
UNDERSTANDING THE RESULT:
-------------------------
The chain returns a dictionary with:
- 'text': The LLM's response
- Other metadata about the execution
"""
print("\n" + "=" * 50)
print("📋 CHAIN EXECUTION COMPLETE")
print("=" * 50)
print(f"Input provided: product='wireless headphones', feature='noise cancellation'")
print(f"\n📝 Generated review:\n{result['text']}")
print("=" * 50)

"""
WHAT HAPPENED BEHIND THE SCENES:
--------------------------------
1. Chain received: {"product": "wireless headphones", "feature": "noise cancellation"}
2. Formatted template: "Write a short review of wireless headphones focusing on its noise cancellation."
3. Sent to LLM
4. Returned response in result['text']
"""
