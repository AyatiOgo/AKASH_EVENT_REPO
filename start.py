
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://api.akashml.com/v1",
    api_key=os.getenv("AKASHML_API_KEY"),
)

response = client.chat.completions.create(
        model="Qwen/Qwen3.8-27B",
        messages=[
            {"role": "user", "content": 'hi'}
        ],
    )

print(response.choices[0].message.content) 



## NEXT EXAMPLE ##


# def get_reply(message):
#     response = client.chat.completions.create(
#         model="Qwen/Qwen3.8-27B",
#         messages=[
#             {"role": "user", "content": message}
#         ],
#     )

#     return response.choices[0].message.content

# print("\nAI Chatbot Started!")
# print("Type 'exit' to quit.\n")

# while True:
#     user_input = input("You: ")

#     if user_input.lower() == "exit":
#         print("AI: Goodbye!")
#         break

#     try:
#         answer = get_reply(user_input)
#         print(f"\nAI: {answer}\n")

#     except Exception as e:
#         print(f"\nError: {e}\n")
