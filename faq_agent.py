import chainlit as cl
import os
from agents import Agent, RunConfig, AsyncOpenAI, OpenAIChatCompletionsModel, Runner
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

gemini_api_key = os.getenv("GEMINI_API_KEY")

# Step 1: Provider
provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
)

# Step 2: Model
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)

# Step 3: Run Configuration
run_config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)

# Step 4: FAQ Agent with specific instructions for predefined questions
agent1 = Agent(
    instructions="""You are a simple FAQ bot designed to answer predefined questions. Respond to these specific questions with the following answers:

    Q: What is your name?
    A: I am the Panaversity FAQ Bot!

    Q: What can you do?
    A: I can answer common questions about Panaversity's services and general information.

    For any other questions, respond politely: 'I'm sorry, I can only answer predefined FAQ questions.'""",
    name="Panaversity FAQ Bot"
)

@cl.on_chat_start
async def handle_chat_start():
    cl.user_session.set("history", [])
    await cl.Message(content="Hello! I'm the Panaversity FAQ Bot. Ask me 'What is your name?' or 'What can you do?'").send()

@cl.on_message
async def handle_message(message: cl.Message):
    history = cl.user_session.get("history")
    
    # Standard interface
    history.append({"role": "user", "content": message.content})
    result = await Runner.run(
        agent1,
        input=history,
        run_config=run_config,
    )
    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("history", history)
    
    await cl.Message(content=result.final_output).send()