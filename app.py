import streamlit as st
import os
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from main import create_weather_agent

# Page configuration
st.set_page_config(page_title="Weather AI Assistant", page_icon="🌤️", layout="wide")

# CSS for chat interface to look like ChatGPT
st.markdown("""
<style>
    .reportview-container {
        background: #ffffff;
    }
    .stChatMessage {
        background-color: transparent !important;
    }
    .stMarkdown p {
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Weather AI Assistant 🌤️")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    with st.spinner("Initializing Agent..."):
        st.session_state.agent = create_weather_agent()
        st.session_state.thread_id = "streamlit-conversation-1"
        st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask about the weather or generate a report..."):
    # Add user message to state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Initialize agent response container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        tool_feedback = []
        
        try:
            # Stream the agent's response
            for chunk in st.session_state.agent.stream(
                {"messages": [("user", prompt)]},
                config=st.session_state.config,
                stream_mode="updates"
            ):
                for node_name, node_output in chunk.items():
                    if "messages" in node_output:
                        for msg in node_output["messages"]:
                            
                            # Handle AI Messages (Text content)
                            if isinstance(msg, AIMessage):
                                if msg.content:
                                    full_response += msg.content
                                    message_placeholder.markdown(full_response + "▌")
                                
                                # Handle Tool Calls (optional visual feedback)
                                if msg.tool_calls:
                                    for tool_call in msg.tool_calls:
                                        with st.status(f"Running tool: {tool_call['name']}...", state="running") as status:
                                            st.write(f"Arguments: {tool_call['args']}")
                                            status.update(label=f"Called {tool_call['name']}", state="complete")
                            
                            # Handle Tool Messages (Results)
                            elif isinstance(msg, ToolMessage):
                                # If a file was created or important feedback
                                if "successfully created" in msg.content or "saved at" in msg.content.lower():
                                    st.success(f"✓ {msg.content}")
                                    full_response += f"\n\n✓ *{msg.content}*"
                                    message_placeholder.markdown(full_response)
            
            # Final update
            message_placeholder.markdown(full_response)
            
            # Add assistant message to history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            st.error(f"An error occurred: {e}")

