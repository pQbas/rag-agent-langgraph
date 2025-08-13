# Imports
import streamlit as st
import agent
import chromadb

# Constants for UI
PAGE_TITLE = "RAG Agent"
PAGE_ICON = "🤖"
FILE_UPLOAD_PROMPT = "Upload your Text file here"
FILE_UPLOAD_TYPE = ".txt"

def setup_ui():
    """
    Configures the Streamlit app page settings and displays the main title.
    """
    st.set_page_config(
        page_title=PAGE_TITLE, 
        page_icon=PAGE_ICON
    ) 
    title = f"{PAGE_ICON} {PAGE_TITLE}"
    st.markdown(f"<h1 style='text-align: center; color: grey;'>{title}</h1>", unsafe_allow_html=True)


    user_file = st.file_uploader(FILE_UPLOAD_PROMPT, type=FILE_UPLOAD_TYPE) 

    return user_file 


def ask_question(user_file):
    global agent_
    
    if user_file is None:
        return

    if prompt := st.chat_input("What is up?"):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner('Please wait...'):
            result = agent_.invoke(prompt)
            response = f"{result['solution']}" 
            with st.chat_message("assistant"):
                st.markdown(response) 
            st.session_state.messages.append({"role": "assistant", "content": response}) 

def main():
    user_file = setup_ui()

    global agent_
    agent_ = agent.RagAgent(user_file) 

    if "messages" not in st.session_state:
        st.session_state.messages = []
 
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
 
    ask_question(user_file)


if __name__ == "__main__":

    chromadb.api.client.SharedSystemClient.clear_system_cache()

    main()
