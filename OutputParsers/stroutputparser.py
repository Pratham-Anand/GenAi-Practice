from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


model=model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 )

template1 =PromptTemplate(template='''
Tell me about the topic :{topic}
''')

template2 = PromptTemplate(template='''
Give the summary of the {text} in 5 lines.
''')

parser=StrOutputParser()

chain=template1 | model | parser | template2 | model | parser

result=chain.invoke({
    'topic':"Black Hole"
})

print(result)

