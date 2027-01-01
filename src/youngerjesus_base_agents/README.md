# Inside a turn

## Purpose

The Python API and CLI use the same loop. Start with [the stock example](../../examples/stock_agent.py) to follow a tool call without network access.

## Responsibilities

The application chooses the identity, data, model and tools. The loop owns ordering, call IDs and stopping conditions. The model proposes an action. Only registered handlers execute it.

## Source map

This guide uses [Hermes Agent at 4ff69a6](https://github.com/Youngerjesus/hermes-agent/tree/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0) as a reading reference.

| Step | Base Agents | Hermes reference |
| --- | --- | --- |
| Ask for a decision | [register_clarify](tools/clarify_tool.py) and [terminal input](hermes_cli/clarify_transport.py) | [clarify_tool](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/tools/clarify_tool.py#L115) |
| Select the CLI mode | [cli.main](cli.py) | [cli.main](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/cli.py#L1728) |
| Bind the model and tool registry | [AIAgent](run_agent.py) | [AIAgent](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/run_agent.py#L216) |
| Decide whether to call the model again | [run_conversation](agent/conversation_loop.py) | [run_conversation](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/agent/conversation_loop.py#L1796) |
| Record calls and results | [run_tool_round](agent/turn_tool_round.py) | [run_tool_round](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/agent/turn_tool_round.py#L50) |
| Validate arguments and invoke the function | [ToolRegistry.prepare and execute](tools/registry.py) | [ToolRegistry.dispatch](https://github.com/Youngerjesus/hermes-agent/blob/4ff69a6e0e445cd2d644103bd9c1cce5f5fb8ca0/tools/registry.py#L1017) |

## Interfaces

Pass a model callable to `AIAgent`. It receives a tuple of [messages](agent/messages.py). Return text to end the turn, or return a tool request to continue. The [Responses adapter](agent/turn_api_call.py) builds provider requests using [turn_request_assembly](agent/turn_request_assembly.py).

[Transcript](agent/transcript.py) connects direct Python calls, CLI turns and delegated runs. Provider adapters record JSON before response normalization. Use the [extension guide](../../README.md#keep-a-transcript-when-extending-an-agent) for validation events and project profiles. Transcript files are independent of CLI replay.

## Following the data

For the example question, the history grows in this order.

```text
Question("How many units of A1 are available?")
ToolCall("demo-1", "lookup_stock", {"sku": "A1"})
ToolResult("demo-1", "A1 has 7 units in stock.")
Answer("A1 has 7 units in stock.")
```

Use `record=turn.append` with an empty list to collect one turn. Append it to your saved history after the call succeeds. See [conversation.py](../../examples/conversation.py).

## Constraints

A call ID must identify one request in the current turn. The final answer consumes a model call. Reduce the example budget to one and the tool can run, but the model has no call left to produce the answer. Budget exhaustion does not undo side effects.

## When to use this package

Use the API for application-owned tools and the CLI for local experiments. The examples keep the provider and data source replaceable so that one turn is easy to reproduce. This project does not promise compatibility with the full Hermes plugin system, messaging gateways or deployment environment.

## Verification

[API tests](../../tests/test_python_api.py) check the exact result returned to the model, including the original call ID. [Loop tests](../../tests/test_loop.py) check ordering, errors and termination. These tests use deterministic model responses. The example's `--live` flag exercises a paid provider.

## Clarify callback

Each question has a stable ID within the call (`q0`, `q1`, …), question text, optional choices and a multi_select flag. Return an answers mapping keyed by ID and an outcome of submitted, cancelled, timed_out or undelivered. An optional notice explains the outcome. Supply strings for single answers and lists of strings for multiple selections. Blank or null means skipped. Missing keys mean unanswered. The model receives ordered responses with the original question, choices_offered, status and user_response.

The terminal uses numbered choices and no automatic timeout. Apps may implement their own timeout. The package reads max_questions and max_choices from the clarify section of its bundled configuration. Override them with the settings argument to register_clarify.

## Reasoning effort

[Route validation](agent/agent_init_fallback.py) checks the model and effort before sending a request. [ResponsesModel](agent/turn_api_call.py) forwards the chosen effort on subsequent tool turns and summaries. [Gemini](agent/transports/gemini.py) sends thinkingConfig.thinkingLevel for Neon. [Anthropic](agent/transports/anthropic.py) uses adaptive thinking with output_config.effort for Opus 5.6 and Fable 5.2. Unsupported combinations fail without changing the requested effort.
