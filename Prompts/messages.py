from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from dotenv import load_dotenv

load_dotenv()


chat_template=ChatPromptTemplate([
    ('system',"Hi you are a helpful {domain} assistant"),       ##dynamic prompt in a conversation done through ChatPromptTemplate
    ('human',"Explain in simple terms , what is {topic}")
    
])

prompt=chat_template.invoke({'domain':'science','topic':'photosynthesis'})

print(prompt)

