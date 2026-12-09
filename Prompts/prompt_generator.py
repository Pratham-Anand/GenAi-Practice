from langchain_core.prompts import PromptTemplate


template =PromptTemplate(template ='''Hi , You are a {role}.                          #Dynamic Prompt with the help of Prompt Template
You work in {field} field.
Tell me about yourself.''',
input_variables=['role','field'],
validate_template=True
                 )


prompt=template.save('template.json')