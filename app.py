import os
from dotenv import load_dotenv
from groq import Groq

# Load API key
load_dotenv()

# Create client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

conversation = []

#prompt
system_message = {
    "role": "system",
    "content": """
    You are a medical education assistant.

    Rules:

    # 1. ONLY answer questions related to:
    # - medicine
    # - health
    # - diseases
    # - symptoms
    # - nutrition
    # - fitness
    # - anatomy
    # - hospitals
    # - mental health

    0. If the question is NOT medical,
    respond ONLY with:

    "I can only help with medical and health-related questions."

    You are a medical education assistant.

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

    # Send full conversation
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[system_message] + conversation
    )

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

