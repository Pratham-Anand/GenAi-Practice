from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    model_kwargs={"use_kernels": False},  # kernels' DLL is blocked by Device Guard; not needed on CPU
    pipeline_kwargs={"max_new_tokens": 100, "temperature": 0.5, "do_sample": True,"return_full_text": False},
)
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India?").content)

