import os
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load API key
load_dotenv()

# Create client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)


# Load vector DB
vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

conversation = []

#prompt
system_message = {
    "role": "system",
    "content": """
    You are a medical education assistant.

    Rules:

    1. ONLY answer questions related to:
    - medicine
    - health
    - diseases
    - symptoms
    - nutrition
    - fitness
    - anatomy
    - hospitals
    - mental health

    2. If the question is NOT medical,
    respond ONLY with:

    "I can only help with medical and health-related questions."

    You are a medical education assistant.

    3. If symptoms appear serious,
    advise professional medical care.

    Rules:
    - Only answer medical questions.
    - Never diagnose.
    - Never prescribe medication.
    - Use simple language.
    - Remember previous conversation.
    """
}

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    # Save user message
    conversation.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Search medical knowledge
    docs = vector_db.similarity_search(
        user_input,
        k=2
    )


    # Build medical context
    context = "\n".join(
        [doc.page_content for doc in docs]
    )


    # Ask model
    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            system_message
        ] + conversation + [
            {
                "role": "user",
                "content": f"""
                Medical knowledge base:
                {context}
                User question:
                {user_input}
                """
            }
        ]
    )

    #Get response
    bot_reply = response.choices[0].message.content

    print("\nMedical Bot:\n")
    print(bot_reply)

    # Save bot reply
    conversation.append(
        {
            "role": "assistant",
            "content": bot_reply
        }
    )







# response = client.chat.completions.create(
#     model="llama-3.3-70b-versatile",
#     messages=[
#         {
            
            # "role": "system",
            # "content": """
            # You are a medical education assistant.

            # Rules:

            # # 1. ONLY answer questions related to:
            # # - medicine
            # # - health
            # # - diseases
            # # - symptoms
            # # - nutrition
            # # - fitness
            # # - anatomy
            # # - hospitals
            # # - mental health

            # 0. If the question is NOT medical,
            # respond ONLY with:

            # "I can only help with medical and health-related questions."

            # 1. ONLY answer medical and health-related questions.

            # 2. Never diagnose diseases.

            # 3. Never prescribe medication.

            # 4. If symptoms sound serious, advise immediate professional care.

            # 5. Always respond in EXACTLY this format:

            # Condition:
            # Symptoms:
            # Common Causes:
            # Basic Care:
            # When to Seek Medical Help:

            # 6. Use simple language.

            # 7.Be calm,clear, and educational.
            # """
#         },
#         {
#             "role": "user",
#             "content": question
#         }
#     ]
# )

