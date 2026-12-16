from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv

load_dotenv()

template1=PromptTemplate(template='''
Generate a joke on the given topic :\n {topic}
''',
input_variables=['topic']
)

template2=PromptTemplate(template='''
Expalain the joke :\n {joke}
''',
input_variables=['joke']
)

parser=StrOutputParser()

model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5)

chain =RunnableSequence(template1 , model , parser ,template2 , model , parser )

result=chain.invoke({
    'topic':"badminton"
})

print(result)