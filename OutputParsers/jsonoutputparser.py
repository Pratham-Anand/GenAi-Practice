from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()


parser=JsonOutputParser()

model=model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 )


template=PromptTemplate(template='''
Give me the name , age and city of the person who lives in {country} \n {format_instruction}
''',
input_variables=['country'],
partial_variables={'format_instruction':parser.get_format_instructions()}    
)

prompt=template.invoke({
    'country':"India"
})

print(prompt)

result=model.invoke(prompt)

# print(type(result))

final_result = parser.parse(result.text)   # turn the model's text into a Python dict

print(final_result)
print(type(final_result))