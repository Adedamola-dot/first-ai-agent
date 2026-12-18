import os
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

# 1. Setup (added timeout & retries for stable connection)
load_dotenv()
client = Groq(timeout=30.0, max_retries=3)

# 2. Find the PDF file automatically
print("Reading document.pdf.pdf...")
reader = PdfReader("document.pdf.pdf")
full_text = ""
for page in reader.pages:
    text = page.extract_text()
    if text:
        full_text += text + "\n"

# 3. Chunk the text
chunks = [chunk.strip() for chunk in full_text.split("\n\n") if len(chunk.strip()) > 50]
if len(chunks) < 2:
    chunks = [line.strip() for line in full_text.split("\n") if len(line.strip()) > 40]

print(f"Document split into {len(chunks)} chunks.")

# 4. Improved Retrieval: Get TOP 3 matching chunks instead of just 1
def retrieve_top_chunks(question, top_n=3):
    keywords = [word.lower().strip("?.,!") for word in question.split() if len(word) > 2]
    
    scored_chunks = []
    for chunk in chunks:
        score = sum(1 for keyword in keywords if keyword in chunk.lower())
        if score > 0:
            scored_chunks.append((score, chunk))
    
    # Sort by highest score first
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    
    # Return top N chunks combined
    top_chunks = [chunk for score, chunk in scored_chunks[:top_n]]
    return "\n\n---\n\n".join(top_chunks)

# 5. Ask a question
question = "What is machine and assembly language?"
print(f"\nUser Question: {question}")

print("Searching document for relevant context...")
context = retrieve_top_chunks(question, top_n=3)

if not context:
    print("Could not find relevant info in the document.")
else:
    print(f"Found context:\n{context[:300]}...\n")
    
    # 6. Send to AI
    print("Sending context to AI...")
    prompt = f"""
    You are a helpful assistant. Answer the user's question using the context provided below.
    Be clear and concise. If the context has related info, explain it using those terms.
    
    Context:
    {context}
    
    Question: {question}
    """
    
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )
    
    print("\n--- AI Answer ---")
    print(response.choices[0].message.content)