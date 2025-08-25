from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os

os.environ["LANGCHAIN_PROJECT"] = "LangSmith-practice-Sequential-LLM-APP"


load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)
# add multipuleseprate LLM model for each prompt

model1 = ChatOpenAI(model='gpt-3.5-turbo', temperature=0.5)
model2 = ChatOpenAI(model='gpt-3.5-turbo', temperature=0.5)

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

#add tag and metadata befor the invoke

config = {
    "tags": ["sequential-chain", "two-llm", "summary"],
    "metadata": {"version": "1.0", "author": "pradeep.dhote" ,"summary": "article summrizer"}   
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=config)

print(result)
