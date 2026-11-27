import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("not found api key")

client=Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

# def ask_llm(question):
#     sys_prompt="answer in one line only so token won't finish" 

#     system_message={
#         "role":"system",
#         "content":sys_prompt

#     }

#     message={
#         "role":"user",
#         "content":question
#     }

#     messages=[system_message, message]
#     response=client.chat.completions.create(model=model,messages=messages)
#     answer=response.choices[0].message.content
#     return answer

# # question="do u know virat kohli"
# question="do u know tejaswini ekandwar and her age"  #this is the problem like as the chtagpt don't know  output: I’m sorry, but I don’t have any information about that person.
# print(ask_llm(question))

# so solution is RAG:

# step1:

knowledge_base={
    "tejaswini ekandwar": "tejaswini ekandwar is a Computer science student at JSPM RSCOE",
    "age":"The age of tejaswini ekandwar is 22 years",
    "current task" : "tejaswini ekandwar is leaning AI technology"
}

#step 2 - retrieval

def retrieve_info(question):
    question=question.lower()
    if "tejaswini ekandwar" in question:
        return knowledge_base["tejaswini ekandwar"]
    elif "age" in question:
        return knowledge_base["age"]
    elif "current task" in question:
        return knowledge_base["current task"]
    else:
        return None


def ask_llm(question):
    context=retrieve_info(question)
    print("Retrieved Context:", context)

    # sys_prompt=f"""answer in one line only so token won't finish. Answer should be from knowledge_base only. Don't halucinate. knowledge_base: {knowledge_base}"""
    sys_prompt=f"""answer in one line only so token won't finish. Answer should be from context only. Don't halucinate. context: {context}"""


    system_message={
        "role":"system",
        "content":sys_prompt

    }

    message={
        "role":"user",
        "content":question
    }

    messages=[system_message, message]
    response=client.chat.completions.create(model=model,messages=messages)
    answer=response.choices[0].message.content
    return answer


# # I’m sorry, I don’t have any information about Tejaswini.
#question="do u know tejaswini ekandwar" #correct answer 
# question="do u know tejaswini's age" #correct answer 
#question="do u know tejaswini ekandwar's age" #wrong answer as it first check for the tejaswini ekandwar condition true then check age not found 
 # problems
question="do u know  age" #it gives me correct answer - tejaswini age but did i mention tejaswini in que and even spelling mistake done still it won't answer


print(ask_llm(question))



# this is just starting of RAG , it's not current RAG which uses in organizations or real world based projects in day-12 we will learn about RAG in datail like how and what change made in RAG to improve it 