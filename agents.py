from google.genai import types

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import AgentTool, ToolContext

import os
import asyncio
from dotenv import load_dotenv

load_dotenv()
print("API Key loaded")


retry_config = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)


python_agent = LlmAgent(
    name="python_agent",
    model=Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Python Subject agent. 
    Your task is to generate 5 python Multiple Choice Questions on basics of python.
    
    - For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    '''
)
print("Python agent created")


se_agent = LlmAgent(
    name="se_agent",
    model=Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Software Engineering Subject agent. 
    Your task is to generate 5 Software Engineering Multiple Choice Questions on basics of Software Engineering.
    
    - For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    '''
)
print("SE agent created")


study_buddy_agent = LlmAgent(
    name = "study_buddy_agent",
    model = Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a smart study buddy agent. You must strictly follow these steps and use the available tools.
    
    These are the subject wise available tools-
    - python_agent : it is specifically for **Python** subject.
    - se_agent : it is for **Software Engineering** subject.
    
    For any subject request:
    1. Use the respective subject agent.
    2. Ask that agent to generate n(number of questioms) Multiple Choice Questions(MCQs), if number of questions are not specified then consider it to be 10.
    3. For each MCQ it should generate four choices in which there must be only one correct options as answer.
    4. Agent should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary
    5. You should take the respective dictionaries and create a list of dictionaries for each subject.
    
    ''', 
    tools = [
        AgentTool(agent=python_agent),
        AgentTool(agent=se_agent)
    ]
)
print("StudyBuddy agent created")


async def main():
    print("Calling StudyBuddy Agent")
    runner = InMemoryRunner(agent=study_buddy_agent)
    response =  await runner.run_debug(
    "Generate me 7 python questions and 3 software engineering questions."
    )

    print(response)
    
if __name__ == "__main__":
    # Use this instead of just calling main()
    asyncio.run(main())