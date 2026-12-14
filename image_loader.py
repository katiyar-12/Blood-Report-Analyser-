# code for loading the pdf 

from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader(
           file_path = "DBMS_Notes (2).pdf",
           mode = "single",
)
docs = loader.load()
print(len(docs))
documents = "\n\n".join([doc for doc in docs])

# flow of the project
# 1. it will take raw input as data from the pdf 
# 2. it will read all the input and found out all the things which are normal , critical and very critical 
# 3. it will give a list of these things 
# 4. i will focus on critical and very critical and tell the llm to explain the probable reason for the shortage in your 
# your body and along side the diet we should take to fullfill that 
# 5.  will prepare a report beautiful form that stuff you get and it will pass this report to that person via email or whatsapp  


# creating the pipeline 
from typing import TypedDict 

class MoniotrPipeline(TypedDict) : 
    raw_input : str