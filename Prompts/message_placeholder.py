from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

chat_template=ChatPromptTemplate([
    ('system',"You are a helpful customer support agent"),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')

])

chat_history=[]  #declred an empty list which will fetch all the previous messages stored

history_file = Path(__file__).parent / 'chat_history.txt'  # same folder as this script

with open(history_file) as f :
        chat_history.extend(f.readlines())


print(chat_history)

prompt=chat_template.invoke({
    'chat_history':chat_history,'query':'Where is my refund?'
})

print(prompt)