"""Follow one stock lookup offline or let an OpenAI model choose the tool."""

import argparse

from youngerjesus_base_agents import AIAgent, ResponsesModel, ToolCall, ToolRegistry, ToolResult, build_system_prompt


def lookup_stock(sku: str) -> str:
    inventory = {"A1": 7, "B2": 0}
    if sku not in inventory:
        return f"Unknown product {sku}."
    return f"{sku} has {inventory[sku]} units in stock."


def stock_tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register("lookup_stock", "Look up current stock by product code.",
                   {"sku": {"type": "string"}}, lookup_stock)
    tools.prompt = build_system_prompt(
        tools, identity="You are an inventory assistant. Always check stock with the tool. Reply in English."
    )
    return tools


def demo_model(history):
    # This stand-in only knows how to handle the fixed A1 question.
    if isinstance(history[-1], ToolResult):
        return history[-1].output
    return ToolCall("demo-1", "lookup_stock", {"sku": "A1"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send the example to OpenAI. Charges apply.")
    args = parser.parse_args()
    tools = stock_tools()
    question = "How many units of A1 are available?"
    if args.live:
        from openai import OpenAI
        with OpenAI(max_retries=0) as client:
            model = ResponsesModel(client, "gpt-5.4-mini", tools, trace=print)
            print(AIAgent(model, max_model_calls=3, registry=tools).run_conversation(question))
    else:
        print(AIAgent(demo_model, max_model_calls=2, registry=tools).run_conversation(question))


if __name__ == "__main__":
    main()
