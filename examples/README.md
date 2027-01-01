# Examples

Run these commands from the repository root after following the [setup instructions](../README.md#run-it-locally). The examples work offline by default.

| Command | What to watch |
| --- | --- |
| `uv run python examples/stock_agent.py` | A deterministic model requests a real Python function. Check the result and the call ID. |
| `uv run python examples/conversation.py` | The caller stores a completed turn, then passes it to a second call. |
| `uv run python examples/project_transcripts.py` | Verify nine direct roles and a rejected draft. See [transcript setup](../README.md#keep-a-transcript-when-extending-an-agent). |
| `uv run python examples/stock_agent.py --live` | An OpenAI model chooses the tool. This sends the prompt, tool schema and result to OpenAI and incurs charges. |

## Adapt the stock example

1. Replace the sample inventory in [stock_agent.py](stock_agent.py) with a lookup in your application. Check the signed-in user's permissions inside the function.
2. Change the name, description and argument schema in `stock_tools()`. Each declared property is required. The keys must match the function's parameters. Return a string, using JSON for structured results.
3. Set the role with `build_system_prompt`. Pass the same registry to the model and the agent.
4. Keep `demo_model` as a predictable test double. To try a real model, set `OPENAI_API_KEY` in the process environment and use `--live`. Keep keys out of source control.

For a service, keep one history per conversation and avoid sharing a mutable registry between concurrent requests. Tool arguments may appear in traces. Set `trace=lambda _: None` on both the model and the agent to suppress them.
