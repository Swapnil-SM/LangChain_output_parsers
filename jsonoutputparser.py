from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
     task="text2text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}  # provide format instructions to the model based on the parser
)


prompt=template.format(topic='black hole') #it will show the prompt with format instructions i.e. Give me 5 facts about black hole and return a json object
print(prompt)
chain = template | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)