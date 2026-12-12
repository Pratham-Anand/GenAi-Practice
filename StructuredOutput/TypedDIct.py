from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict,Optional,Literal,Annotated

load_dotenv()

class Review(TypedDict):

    key_themes : Annotated[list[str], "Write down all the key themes in the review in a list"]
    summary :    Annotated[str,"Write a short summary about the review"]
    sentiment : Annotated[Literal["pos","neg"],"Return sentiment of the review either as positive ,negative or neutral"]
    pros    :  Annotated[Optional[list[str]],"Write down all the pros discuess in the review in the list"]
    cons    :Annotated[Optional[list[str]],"Write down all the cons discuess in the review in the list"]
    name   : Annotated[Optional[str],"Write down the name of the reviewer"]



model =ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

structured_model =model.with_structured_output(Review)   ## we use the with_structured_output method just before the model.invoke to specify the data format we want in output.


result=structured_model.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by Nitish Singh
""")


review :Review ={'name':32}     ##Here , I am able to pass the  different datatype to the name attribute .So , we see validation is not performed by TypedDict
print(review["name"])


# result['name']=32
# print(result['name'])
# print(result)
print(type(result))

