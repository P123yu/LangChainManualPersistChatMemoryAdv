import os
import uuid
import json
from typing import List, Optional
from typing_extensions import Annotated
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from fastapi.middleware.cors import CORSMiddleware
import psycopg
from langchain_postgres import PostgresChatMessageHistory
from langchain.tools import tool

# Load environment variables
load_dotenv()

# --- 0. DATABASE SETUP (handled by langchain-postgres) ---

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/langchain-manual")
TABLE_NAME = "chat_history"

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with persistent memory. "
    "You CAN remember previous messages in this conversation. "
    "The messages before the current one are your conversation history - use them to answer follow-up questions. "
    "Use tools when necessary to provide accurate info."
)

# Create the chat_history table automatically on startup
PostgresChatMessageHistory.create_tables(psycopg.connect(DB_URL), TABLE_NAME)
print("[OK] Database connected & chat_history table ready!")


def to_uuid(session_id: str) -> str:
    """Convert any string session_id to a deterministic UUID."""
    try:
        uuid.UUID(session_id)
        return session_id  # Already a valid UUID
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, session_id))


def get_session_history(session_id: str) -> PostgresChatMessageHistory:
    """Get a PostgresChatMessageHistory instance for the given session."""
    conn = psycopg.connect(DB_URL)
    return PostgresChatMessageHistory(
        TABLE_NAME,
        to_uuid(session_id),
        sync_connection=conn,
    )


# --- 1. TOOLS DEFINITION ---

@tool
def get_weather(city: str) -> str:
    """Get current weather for a specific city. Input should be a city name."""
    weather_data = {
        "mumbai": "32°C, Sunny",
        "bangalore": "24°C, Pleasant",
        "delhi": "38°C, Hot",
        "new york": "15°C, Rainy"
    }
    return weather_data.get(city.lower(), f"Weather data for {city} is currently unavailable.")

@tool
def get_balance(user_id: str) -> str:
    """Fetch the account balance for a user. Input should be a numeric user ID (e.g., '123')."""
    balances = {
        "123": "₹10,500.25",
        "456": "₹2,000.00",
        "789": "₹50,000.00"
    }
    return balances.get(user_id, "User ID not found in system.")

# Define the list of tools
tools = [get_weather, get_balance]

# Map names to tools for the agent loop
available_tools = {t.name: t for t in tools}

# --- 2. AGENT LOGIC ---

llm = ChatOpenAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    openai_api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL"),
    temperature=0
).bind_tools(tools)

async def run_agent_loop(messages: List[BaseMessage]):
    current_messages = list(messages)
    
    for _ in range(5):
        response = llm.invoke(current_messages)
        current_messages.append(response)
        
        if not response.tool_calls:
            return response.content
        
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            if tool_name in available_tools:
                tool_to_run = available_tools[tool_name]
                # LangChain tools can be invoked with the dictionary of arguments
                tool_result = tool_to_run.invoke(tool_args)
                current_messages.append(ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=str(tool_result)
                ))
            else:
                current_messages.append(ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=f"Tool {tool_name} not found."
                ))
    
    return current_messages[-1].content

# --- 3. FASTAPI APPLICATION ---

app = FastAPI(title="Gemini Chatbot with Persistent Memory")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        # 1. Get history manager for this session
        history = get_session_history(request.session_id)

        # 2. If new session, add system message
        if len(history.messages) == 0:
            history.add_message(SystemMessage(content=SYSTEM_PROMPT))
        
        # 3. Add user message (auto-persisted to DB)
        history.add_user_message(request.message)

        # 4. Get all messages as LangChain objects (already converted!)
        lc_messages = history.messages

        # 5. Run Agent Loop
        final_content = await run_agent_loop(lc_messages)
        
        # 6. Save assistant response (auto-persisted to DB)
        history.add_ai_message(final_content)
        
        return {"response": final_content}
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    """Fetch chat history for a session (excludes system messages from UI)."""
    try:
        history = get_session_history(session_id)
        # Filter out system messages for the frontend
        ui_messages = [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
            for m in history.messages
            if not isinstance(m, SystemMessage)
        ]
        return {"history": ui_messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
