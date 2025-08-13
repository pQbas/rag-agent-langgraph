import os
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek

llm_deepseek = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
    max_tokens=2000,
    timeout=30000,
    max_retries=1,
    api_key = os.getenv('DEEPSEEK_API_KEY')
)

if os.getenv('MODEL') == 'deepseek':
    model = llm_deepseek
else:
    exit()
