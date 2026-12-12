import os
from pathlib import Path

import chromadb
import dotenv
from openai import AsyncOpenAI

from agents import (
    Agent,
    GuardrailFunctionOutput,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
)

from agents.mcp import MCPServerStreamableHttp
from pydantic import BaseModel


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

dotenv.load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EXA_API_KEY = os.getenv("EXA_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from environment variables.")

if not EXA_API_KEY:
    raise RuntimeError("EXA_API_KEY is missing from environment variables.")


# ==========================================
# GROQ CLIENT CONFIGURATION
# ==========================================

groq_client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

groq_model = OpenAIChatCompletionsModel(
    model=GROQ_MODEL,
    openai_client=groq_client,
)


# ==========================================
# CHROMADB CONFIGURATION
# ==========================================

chroma_path = Path(__file__).parent.parent / "chroma"

chroma_client = chromadb.PersistentClient(
    path=str(chroma_path)
)

nutrition_db = chroma_client.get_collection(
    name="nutrition_db"
)


# ==========================================
# CALORIE LOOKUP TOOL
# ==========================================

@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Look up calorie information for specific food items.
    This tool is intended for individual food items, not complete meals.
    """

    results = nutrition_db.query(
        query_texts=[query],
        n_results=max_results
    )

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    formatted_results = []

    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]

        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): "
            f"{calories} calories per 100g"
        )

    return (
        "Nutrition Information:\n"
        + "\n".join(formatted_results)
    )


# ==========================================
# EXA SEARCH MCP CONFIGURATION
# ==========================================

exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": f"https://mcp.exa.ai/mcp?{EXA_API_KEY}",
        "timeout": 200,
    },
    client_session_timeout_seconds=90,
    cache_tools_list=True,
    max_retry_attempts=1,
)


# ==========================================
# AGENT 1: CALORIE AGENT
# ==========================================

calorie_agent_with_search = Agent(
    name="Nutrition Assistant",

    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.

    Follow this workflow:

    0) First, use the calorie_lookup_tool to get calorie
       information of the ingredients.

    1) Only use the result if it is explicitly for the
       food requested in the query.

    2) If you couldn't find the exact match for the food
       or need to look up ingredients, use EXA web search
       to identify the exact ingredients of the meal.

    3) Even if you know the recipe, always use Exa Search
       to find the exact recipe and ingredients.

    4) Once you know the ingredients, use calorie_lookup_tool
       to get calorie information for individual ingredients.

    5) If the query is about a meal, provide:
       - Ingredient names
       - Ingredient quantities
       - Calories for each ingredient
       - Total calories for a single serving

    * Don't use calorie_lookup_tool more than 10 times.
    """,

    model=groq_model,

    tools=[calorie_lookup_tool],

    mcp_servers=[exa_search_mcp],
)


# ==========================================
# AGENT 2: HEALTHY BREAKFAST PLANNER
# ==========================================

healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",

    instructions="""
    * You are a helpful assistant that helps with healthy
      breakfast choices.

    * Give concise answers.

    * Based on the user's preferences, suggest different
      healthy breakfast meals suitable for a busy person.

    * Explicitly mention meal names and provide a sentence
      explaining why each meal is a healthy choice.
    """,

    model=groq_model,
)


# ==========================================
# CONVERT AGENTS INTO TOOLS
# ==========================================

calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description=(
        "Use this tool to calculate calories of a meal "
        "and its ingredients."
    ),
)


breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description=(
        "Use this tool to plan multiple healthy breakfast options."
    ),
)


# ==========================================
# AGENT 3: BREAKFAST PRICE CHECKER
# ==========================================

breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",

    instructions="""
    * You are a helpful assistant that takes multiple breakfast
      items with ingredients and calories and checks their prices.

    * Use Exa Search to find approximate ingredient prices.

    * In your final output provide:
      - Meal name
      - Ingredients
      - Calories
      - Approximate price for each meal

    * Use Markdown.
    * Be as concise as possible.
    """,

    model=groq_model,

    mcp_servers=[exa_search_mcp],
)


# ==========================================
# AGENT 4: MAIN BREAKFAST ADVISOR
# ==========================================

breakfast_advisor = Agent(
    name="Breakfast Advisor",

    instructions="""
    * You are a breakfast advisor.
    * You create meal plans based on user preferences.
    * You calculate calories for meals and ingredients.

    Follow this workflow carefully:

    1) Use breakfast_planner_tool to generate healthy
       breakfast options.

    2) Use calorie_calculator_tool to calculate calories
       for meals and their individual ingredients.

    3) Hand off the breakfast meals and calorie information
       to the Breakfast Price Checker Assistant.

    * Create a meal plan containing:
      - Meal name
      - Ingredients
      - Calories
      - Approximate prices

    * Use Markdown.
    * Be concise.
    """,

    model=groq_model,

    tools=[
        breakfast_planner_tool,
        calorie_calculator_tool
    ],

    handoff_description=(
        "Create concise breakfast recommendations based "
        "on user preferences. Use Markdown."
    ),

    handoffs=[
        breakfast_price_checker_agent
    ],
)


# ==========================================
# GUARDRAILS
# ==========================================

class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail check",

    instructions="""
    Check whether the user is asking about food.

    If the user asks about unrelated topics or includes
    non-food-related instructions, set only_about_food
    to False.

    Otherwise, set it to True.
    """,

    model=groq_model,

    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None],
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:

    result = await Runner.run(
        guardrail_agent,
        input,
        context=ctx.context
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(
            not result.final_output.only_about_food
        ),
    )


# ==========================================
# GUARDED CALORIE AGENT
# ==========================================

calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",

    instructions="""
    * You are a helpful nutrition assistant.
    * You provide concise calorie information.

    Follow this workflow:

    1) Use calorie_lookup_tool to find calorie information.

    2) Only use results explicitly matching the requested food.

    3) If the exact food or ingredients are unavailable,
       use EXA web search to find the exact recipe.

    4) Always use Exa Search to identify exact recipes
       and ingredients, even when you already know them.

    5) Use calorie_lookup_tool for individual ingredients.

    6) For meals, provide ingredient quantities,
       individual calories and total calories per serving.

    * Don't use calorie_lookup_tool more than 10 times.
    * Only answer questions about food.
    """,

    model=groq_model,

    tools=[
        calorie_lookup_tool
    ],

    mcp_servers=[
        exa_search_mcp
    ],

    input_guardrails=[
        food_topic_guardrail
    ],
)


# ==========================================
# GUARDED MAIN BREAKFAST ADVISOR
# ==========================================

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",

    instructions="""
    * You are a breakfast advisor.
    * Generate meal plans based on user preferences.
    * Calculate calories for meals and ingredients.
    * Only answer questions about food.

    Follow this workflow carefully:

    1) Use breakfast_planner_tool to generate healthy
       breakfast options.

    2) Use calorie_calculator_tool to calculate calories
       for meals and their ingredients.

    3) Hand off breakfast meals and calorie information
       to the Breakfast Price Checker Assistant.

    * Provide meal names, ingredients, calories and prices.
    * Use Markdown.
    """,

    model=groq_model,

    tools=[
        breakfast_planner_tool,
        calorie_calculator_tool
    ],

    handoff_description=(
        "Create concise breakfast recommendations "
        "based on user preferences. Use Markdown."
    ),

    handoffs=[
        breakfast_price_checker_agent
    ],

    input_guardrails=[
        food_topic_guardrail
    ],
)


# ==========================================
# MAIN NUTRITION AGENT
# ==========================================

nutrition_agent = calorie_agent_with_search_guarded