# Langchain imports
from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
import chromadb
# from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langgraph.checkpoint.memory import MemorySaver
# from langchain_community.tools.tavily_search import TavilySearchResults

# Chains imports
from chains.document_relevance import document_relevance
from chains.evaluate import evaluate_docs
from chains.generate_answer import generate_chain
from chains.question_relevance import question_relevance

# Graph imports
from state import GraphState
from langgraph.graph import END, StateGraph

# Load environment variables
from dotenv import load_dotenv
import streamlit as st
load_dotenv()

config = {"configurable": {"thread_id": "1"}}



class Retriever:
    def __init__(self, user_file):
        self.retriever = self.handle_file_upload(user_file)

    def handle_file_upload(self, user_file):

        if user_file is None:
            return
        documents = [user_file.read().decode()]
        splitter = CharacterTextSplitter.from_tiktoken_encoder(chunk_size=200, chunk_overlap=30)
        doc_splits = splitter.create_documents(documents)

        # Create the embeddings for the text file
        # embedding_function = OpenAIEmbeddings()
        # embedding_function = OllamaEmbeddings(model="granite-embedding")
        embedding_function = OllamaEmbeddings(model="nomic-embed-text")

        chroma_db = Chroma.from_documents(
            documents=doc_splits, 
            collection_name= 'rag-chroma', 
            embedding = embedding_function,
            persist_directory="./.chroma"
        ) 

        st.success("Text file embeddings were successfully inserted into VectorDB")

        return chroma_db.as_retriever() 

    def invoke(self, question):
        return self.retriever.invoke(question)


    def retrieve(self, state: GraphState):
        """
        Retrieves documents relevant to the user's question.
        """    
        question = state["question"]
        documents = self.retriever.invoke(question)
        return {"documents": documents, "question": question}



class RagAgent:
    def __init__(self, user_file):
        self.retriever = Retriever(user_file)
        self.graph = self.create_graph()
 
    def create_graph(self): 
        """
        Creates and configures the state graph for handling queries and generating answers.
        """    
        workflow = StateGraph(GraphState)
        
        # Adding nodes
        workflow.add_node("Retrieve Documents", self.retriever.retrieve)
        workflow.add_node("Grade Documents", self.evaluate)
        workflow.add_node("Generate Answer", self.generate_answer)
        # workflow.add_node("Search Online", search_online)

        # Setting the entry point and edges
        workflow.set_entry_point("Retrieve Documents")
        workflow.add_edge("Retrieve Documents", "Grade Documents")
        workflow.add_conditional_edges(
            "Grade Documents",
            self.any_doc_irrelevant,
            {
                # "Search Online": "Search Online",
                "Generate Answer": "Generate Answer",
            },
        )

        workflow.add_conditional_edges(
            "Generate Answer",
            self.hallucinations,
            {
                "Hallucinations detected": "Generate Answer",
                "Answers Question": END,
                # "Question not addressed": "Search Online",
                "Question not addressed": END,
            },
        )
        # workflow.add_edge("Search Online", "Generate Answer")
        workflow.add_edge("Generate Answer", END)

        memory = MemorySaver()

        graph = workflow.compile(checkpointer=memory)
        
        # Generate a graphical representation of the workflow
        graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
        
        return graph 


    def invoke(self, question):
        return self.graph.invoke(input={"question": question}, config = config)


    def evaluate(self, state: GraphState):
        """
        Filters documents based on their relevance to the question.
        """
        question = state["question"]
        documents = state["documents"]

        filtered_docs = []
        online_search = False
        for document in documents:
            response = evaluate_docs.invoke({"question": question, "document": document.page_content})
            result = response.score
            if result.lower() == "yes":
                filtered_docs.append(document)
            else:
                online_search = True
                
        return {"documents": filtered_docs, "question": question, "online_search": online_search}


    def generate_answer(self, state: GraphState):
        """
        Generates an answer based on the retrieved documents.
        """    
        question = state["question"]
        documents = state["documents"]

        solution = generate_chain.invoke({"context": documents, "question": question})
        return {"documents": documents, "question": question, "solution": solution}



    def hallucinations(self, state: GraphState):
        """
        Checks for hallucinations in the generated answers.
        """    
        question = state["question"]
        documents = state["documents"]
        solution = state["solution"]

        score = document_relevance.invoke(
            {"documents": documents, "solution": solution}
        )

        if score.binary_score:
            score = question_relevance.invoke({"question": question, "solution": solution})
            if score.binary_score:
                return "Answers Question"
            else:
                return "Question not addressed"
        else:
            return "Hallucinations detected"


    def any_doc_irrelevant(self, state):
        """
        Determines whether any document is irrelevant, triggering online search.
        """   
        # if state["online_search"]:
        #     return "Search Online"
        # else:
        #     return "Generate Answer"
        return "Generate Answer"


# def search_online(state: GraphState):
#     """
#     Searches online for additional context if the answer cannot be generated locally.
#     """    
#     question = state["question"]
#     documents = state["documents"]
#     tavily_client = TavilySearchResults(k=2)
#     response = tavily_client.invoke({"query": question})
#     results = "\n".join([element["content"] for element in response])
#     results = Document(page_content=results)
#     if documents is not None:
#         documents.append(results)
#     else:
#         documents = [results]
#     return {"documents": documents, "question": question}
#

