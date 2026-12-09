from langchain_core.prompts import PromptTemplate,load_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv


load_dotenv()

model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 , max_output_tokens=100)

result=model.invoke("I am just writing this to tell myself that this is the static prompt")  ##Static Prompt
print(result.content)

#2 types of prompts =>
# Static Prompt
# Dynamic Prompt

#Dynamic Prompt

# template =PromptTemplate(template ='''Hi , You are a {role}.                          #Dynamic Prompt with the help of Prompt Template
# You work in {field} field.
# Tell me about yourself.''',
# input_variables=['role','field']
#                  )

template=load_prompt('template.json')    ##2nd benefit which is reusability is coded in this line .We are reusing the prompt template which is in template.json..


role=input("Type the role:")
field=input("Type the field in whicn the person works :")


# prompt=template.invoke(
#     {
#         'role':role,
#         'field':field
#     }
# )

chain=template | model        ##we are using chains here which is the 3rd benefit of PromptTemplate over fstring
result = chain.invoke({
         'role':role,
         'field':field
     })

# result=model.invoke(prompt)

print(result)

# Why use Prompt Template over fstring.
# Default Validation 
# Reusable 
# Langchain Ecosystem (through chains)
