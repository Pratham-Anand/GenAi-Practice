from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 
from dotenv import load_dotenv

load_dotenv()

model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 )

parser=StrOutputParser()

template1 =PromptTemplate(template='''
Tell me information about the topic \n {topic}
''',
input_variables=['topic'] 
)

template2 =PromptTemplate(template='''
Give me the most important 5 facts out of the provided \n {text}
''',
input_variables=['text'] 
)

chain = template1 | model | parser | template2 | model | parser

output= chain.invoke({
    'topic': "Milky Way Galaxy"
})

print(output)