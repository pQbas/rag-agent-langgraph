from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv()

import chains.llm as llm

prompt = hub.pull("rlm/rag-prompt")

generate_chain = prompt | llm.model | StrOutputParser()
