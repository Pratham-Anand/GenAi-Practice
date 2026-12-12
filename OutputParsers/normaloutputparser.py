from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 )

template1 =PromptTemplate(template='''
Tell me about the topic :{topic}
''')

template2 = PromptTemplate(template='''
Give the summary of the {text} in 5 lines.
''')

prompt=template1.invoke({
    'topic':"Black Hole"
})

result=model.invoke(prompt)

prompt2=template2.invoke({
    'text':result.content
    })

final_result=model.invoke(prompt2)

print(final_result.content)

