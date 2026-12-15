
import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from food_waste_agent.orchestrator import run_agent


load_dotenv(override=True)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def ask_gemini(
    user_message,
    forecast_df,
    inventory_df,
    approval_responses=None,
    policy_config=None,
    db_path="data/agent_memory.db",
):
    """
    Gemini decides when to call the inventory Agent.
    Python executes the actual business logic.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    client = genai.Client(api_key=api_key)

    run_agent_function = types.FunctionDeclaration(
        name="run_inventory_agent",
        description=(
            "Analyze the current demand forecast and inventory, "
            "generate business recommendations, save decisions, "
            "and apply the human approval workflow."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {},
        },
    )

    agent_tool = types.Tool(
        function_declarations=[run_agent_function]
    )

    system_instruction = """
    You are an AI assistant for a Food Waste Reduction Agent.

    Your responsibilities:
    1. Understand the user's inventory-related request.
    2. Call run_inventory_agent when an inventory analysis
       or business recommendation is requested.
    3. Explain the recommendations returned by the tool.
    4. Clearly explain approval statuses.

    Important rules:
    - Never invent inventory quantities or demand forecasts.
    - Never calculate or change business decisions yourself.
    - Python tools are the source of truth for decisions.
    - Never claim that an action was executed unless the
      tool explicitly confirms execution.
    - Recommendations awaiting approval must remain pending.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[agent_tool],
            temperature=0,
        ),
    )

    function_calls = response.function_calls

    if not function_calls:
        return {
            "tool_called": False,
            "message": response.text or "",
            "agent_result": None,
        }

    # Execute the Agent only once per user request.
    agent_result = run_agent(
        forecast_df=forecast_df,
        inventory_df=inventory_df,
        approval_responses=approval_responses,
        policy_config=policy_config,
        db_path=db_path,
    )

    # Return the Python result to Gemini.
    function_response_parts = []

    for function_call in function_calls:
        if function_call.name != "run_inventory_agent":
            raise ValueError(
                f"Unknown tool requested: {function_call.name}"
            )

        function_response_parts.append(
            types.Part.from_function_response(
                name=function_call.name,
                response={
                    "result": json.dumps(agent_result, default=str)
                },
            )
        )

    tool_response_content = types.Content(
    role="user",
    parts=function_response_parts,
)

    if not response.candidates or not response.candidates[0].content:
        raise RuntimeError("Gemini did not return a valid function-call response.")

    final_response = client.models.generate_content(
    model=MODEL_NAME,
    contents=[
        # Original user request
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=user_message)
            ],
        ),

        # Gemini's function call
        response.candidates[0].content,

        # Python tool response
        tool_response_content,
    ],
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0,
    ),
)

    return {
        "tool_called": True,
        "message": final_response.text or "",
        "agent_result": agent_result,
    }
