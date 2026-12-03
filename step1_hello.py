import os
import json
from dotenv import load_dotenv
from groq import Groq

# 1. Load the secret key from the .env file
load_dotenv()

# The Groq client automatically looks for the GROQ_API_KEY environment variable
client = Groq()

# 2. Define our "Tool" (a normal Python function)
def calculate(operation, num1, num2):
    if operation == "add":
        return num1 + num2
    elif operation == "multiply":
        return num1 * num2
    return "Unknown operation"

# 3. Define the Tool Schema for the AI
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "A simple calculator. Use this for math.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "The math operation: 'add' or 'multiply'",
                    },
                    "num1": {"type": "number", "description": "First number"},
                    "num2": {"type": "number", "description": "Second number"}
                },
                "required": ["operation", "num1", "num2"],
            },
        },
    }
]

# 4. Setup the conversation
messages = [{"role": "user", "content": "What is 154 multiplied by 32?"}]
print(f"User: {messages[0]['content']}")

# 5. First API call (AI decides to use the tool)
print("Sending request to the cloud...")
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

response_message = response.choices[0].message

# 6. The Loop!
if response_message.tool_calls:
    tool_call = response_message.tool_calls[0]
    print(f"\n🤖 AI is thinking... It wants to use the '{tool_call.function.name}' tool.")
    
    # We must add the AI's request to the message history
    messages.append(response_message)
    
    # Parse arguments and run the tool
    args = json.loads(tool_call.function.arguments)
    result = calculate(args["operation"], args["num1"], args["num2"])
    print(f"💻 Tool executed. Result: {result}")
    
    # We must add the tool's result to the message history
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_call.function.name,
        "content": str(result)
    })
    
    # 7. Second API call (AI gives the final answer)
    print("\nSending result back to the AI...")
    second_response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages
    )
    
    print(f"\nFinal Answer: {second_response.choices[0].message.content}")

else:
    print(f"\nAI answered directly: {response_message.content}")