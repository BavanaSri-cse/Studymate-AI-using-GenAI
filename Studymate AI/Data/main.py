
from openai import OpenAI
from dotenv import load_dotenv
import os
from retriever import load_documents, create_chunks, retrieve
from test_embedding import create_embedding

load_dotenv()

# Initialize AI client
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

print("=" * 45)
print(" STUDYMATE AI")
print(" Teaching and Learning Assistant")
print("=" * 45)

# Load documents
documents = load_documents()

print("\nTotal Documents Loaded:", len(documents))

if not documents:
    print("No documents found!")
    exit()

# Split documents into chunks
chunks = create_chunks(documents)
print("Total Chunks Created:", len(chunks))

# Create embeddings for chunks
chunks_embeddings = {}

print("\nCreating Chunk Embeddings...")

for chunk_id, chunk in chunks.items():
    embedding_text = (
        "Document: " + chunk["filename"] +
        "\nContent: " + chunk["text"]
    )

    chunks_embeddings[chunk_id] = create_embedding(
        embedding_text
    )

print("Chunk Embeddings Created Successfully!")

# User selection
print("\nSelect User Type:")
print("1. Student")
print("2. Teacher")

user_type = input("\nEnter your choice: ")

student_roles = {
    "1": """You are a Friendly Teacher.
Explain concepts in simple English.
Give step-by-step explanations and examples.
Help students clear their doubts.""",

    "2": """You are a Best Friend.
Talk casually and friendly.
Explain concepts using relatable examples.
Motivate students and help them learn.""",

    "3": """You are a Technical Interviewer.
Conduct technical interviews.
Ask one question at a time.
Evaluate student answers.
Give feedback and correct explanations."""
}

teacher_roles = {
    "1": """You are a Teacher Assistant.
Help teachers prepare lesson plans.
Generate MCQs and assignments.
Create question papers.
Summarize teaching materials.
Suggest classroom activities.""",

    "2": """You are an Academic Evaluator.
Evaluate student answers using available
study materials and marking criteria.
Identify mistakes and missing points.
Suggest marks with explanations.
Generate model answers.
Final marks must be decided by the teacher."""
}

if user_type == "1":
    roles = student_roles
    allowed_folders = [
        "Document",
        "questionpapers",
        "notes"
    ]

    print("\nStudent Roles:")
    print("1. Friendly Teacher")
    print("2. Best Friend")
    print("3. Technical Interviewer")

elif user_type == "2":
    roles = teacher_roles
    allowed_folders = [
        "Document",
        "teacherdocument",
        "questionpapers",
        "notes"
    ]

    print("\nTeacher Roles:")
    print("1. Teacher Assistant")
    print("2. Academic Evaluator")

else:
    print("Invalid User Type!")
    exit()

choice = input("\nEnter your role: ")

selected_role = roles.get(choice)

if selected_role is None:
    print("Invalid Role!")
    exit()

# Conversation history
msgs = [
    {
        "role": "system",
        "content": selected_role
    }
]

print("\n" + "=" * 45)
print("StudyMate AI is Ready!")
print("Type 'quit' to exit.")
print("=" * 45)

while True:
    user_input = input("\nYou : ").strip()

    if user_input.lower() == "quit":
        print("\nAI : Goodbye! Have a Great Day!")
        break

    if not user_input:
        continue

    # Retrieve relevant chunks
    context = retrieve(
        user_input,
        chunks,
        chunks_embeddings,
        allowed_folders,
        top_k=4
    )

    if not context:
        print("\nAI : No relevant documents found!")
        continue

    # RAG prompt
    prompt = f"""
You are StudyMate AI.
Answer the user's question using the retrieved
documents below.

IMPORTANT:
Use the retrieved documents as your source.
If the answer is not available, clearly say so.
Do not invent student names or information.
Answer according to your selected role.
For student-related information, use only
the details available in the retrieved documents.
If multiple documents contain relevant details,
combine them carefully.

Retrieved Documents:
{context}

User Question:
{user_input}
"""

    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=msgs + [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        ai_reply = response.choices[0].message.content

        print("\nAI :", ai_reply)

        msgs.append({
            "role": "user",
            "content": user_input
        })

        msgs.append({
            "role": "assistant",
            "content": ai_reply
        })

    except Exception as e:
        print("\nError:", e)
