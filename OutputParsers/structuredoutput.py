from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()

schema = [
    ResponseSchema(name='fact_1', description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2', description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3', description='Fact 3 about the topic'),
]


parser=StructuredOutputParser.from_response_schemas(schema)

model=model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature =1.5 )

template=PromptTemplate(template='''
Give me the 3 facts of  {topic} \n {format_instruction}
''',
input_variables=['topic'],
partial_variables={'format_instruction':parser.get_format_instructions()}    
)

chain=template | model | parser
result=chain.invoke({
    'topic':"Black Hole"
})

print(result)