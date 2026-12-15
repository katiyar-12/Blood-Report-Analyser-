# flow of the project
# 1. it will take raw input as data from the pdf 
# 2. it will read all the input and found out all the things which are normal , critical and very critical 
# 3. it will give a list of these things 
# 4. i will focus on critical and very critical and tell the llm to explain the probable reason for the shortage in your 
# your body and along side the diet we should take to fullfill that 
# 5.  will prepare a report beautiful form that stuff you get and it will pass this report to that person via email or whatsapp  


from docling.document_converter import DocumentConverter

converter = DocumentConverter()
result = converter.convert("blood report.pdf")  # accepts local path or URL
documents = result.document.export_to_markdown()




# building our model  
from langchain.chat_models import init_chat_model 

model = init_chat_model(
        "groq:openai/gpt-oss-20b" ,
        max_retries=10,  # Increase for unreliable networks (default: 6)
        timeout=120,  # Seconds; increase for slow connections
    )




# creating the pipeline 
from typing import TypedDict 

class MonitorPipeline(TypedDict) : 
    raw_input : str
    picked_text : str
    formatted_text : str 


def picked_node(state : MonitorPipeline) -> dict : 
    """stage1. ai will pick the all things from blood report which are below than normal range from blood report """

    prompt = f"""
        Extract all blood nutrients, vitamins, and minerals with values below
        their normal reference range from the report.

        Group them into exactly two lists:
        1. Very Critical
        2. Critical

        Report:
        {state["raw_input"]}
    """

    response = model.invoke(prompt) 

    return {"picked_text" : response.content.strip()} 

def format_node(state : MonitorPipeline) -> dict : 
    """Stage 2. ai will get the critical and very critical deficiencies in a persons body via a blood report"""

    prompt = f"""
        You are a professional nutrition analysis assistant.

        Analyze the following extracted blood report deficiencies:

        {state["picked_text"]}

        For every deficiency listed under 'Critical' and 'Very Critical',
        recommend specific foods that can help improve the intake of that particular nutrient.

        Instructions:
        1. Analyze every deficiency separately.
        2. For each deficiency, suggest 5-8 specific food items rich in that nutrient.
        3. Include vegetables, fruits, nuts, seeds, dairy products, pulses, eggs, fish or meat wherever relevant.
        4. Prioritize affordable and easily available Indian food options.
        5. Mention specific Indian dishes or food combinations that can help increase the intake of that nutrient.
        6. Explain briefly why each recommended food is beneficial for that particular deficiency.
        7. Mention combinations that improve nutrient absorption wherever scientifically supported.
        8. Do not give generic recommendations. Every food recommendation must be relevant to the specific deficient nutrient.
        9. Do not repeat the same food list for different deficiencies unless that food is genuinely a good source of both nutrients.
        10. Do not recommend supplements or medications or provide dosages.
        11. Clearly mention when dietary changes alone may not be sufficient, especially for severe deficiencies.
        12. Do not claim that food alone can cure a deficiency.

        Output format:

        For each deficiency, provide:
        - Deficiency name
        - Best food sources
        - Vegetables and fruits
        - Indian food options
        - Nutrient absorption tips
        - Important dietary considerations

        Cover every deficiency in both Critical and Very Critical categories.
        Do not skip any deficiency.
        Do not introduce deficiencies that are not present in the input.

        Return only the recommendations in a clearly structured format.
        """

    response = model.invoke(prompt) 
    
    return {"formatted_text" : response.content.strip()}


    
from langgraph.graph import StateGraph , START , END 

graph = StateGraph(MonitorPipeline) 

graph.add_node("picked" , picked_node) 
graph.add_node("format" , format_node) 

graph.add_edge(START , "picked")
graph.add_edge("picked" , "format")
graph.add_edge("format" , END)

app = graph.compile()
response = app.invoke({"raw_input" : documents })


print(response["formatted_text"])