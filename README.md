# Base Agents

Build a Python agent from scratch and follow each step from a model request to a tool call and a final answer.

Base Agents is an independent learning project inspired by [Hermes Agent](https://github.com/NousResearch/hermes-agent). It follows the original control flow in a smaller implementation you can read, run, and reuse. Bring your own Python functions and model, or use the CLI to inspect a turn.

[Run locally](#run-it-locally) · [Build an agent](#build-an-agent-in-your-project) · [CLI permissions](#choose-what-the-cli-can-do) · [Read the source](src/youngerjesus_base_agents/README.md)

## Run it locally

Install Python 3.12 or later and [uv](https://docs.astral.sh/uv/). Run the following commands in a terminal.

```sh
git clone https://github.com/Youngerjesus/base-agents-public.git
cd base-agents-public
uv sync --locked
uv run python examples/stock_agent.py
```

The example uses a deterministic model and a real inventory function. No API key is needed. The last line should read `A1 has 7 units in stock.`

1. The model requests `lookup_stock` with product code `A1` and call ID `demo-1`.
2. The registry validates the arguments and calls the function you supplied.
3. The loop returns the result under `demo-1`. The second model response ends the turn.

Change the quantity in [stock_agent.py](examples/stock_agent.py) and run it again. The answer changes because the function runs on every request. See [examples](examples/README.md) for a second turn with saved history.

## Build an agent in your project

In a different Python project, install the `youngerjesus-base-agents` distribution directly from GitHub. The similarly named projects on PyPI are unrelated.

```sh
uv add "git+https://github.com/Youngerjesus/base-agents-public.git"
```

If you used the private prototype, change `from base_agent import ...` to `from youngerjesus_base_agents import ...` and replace the old dependency. The CLI command remains `agents`.

Save the following as `main.py`. The agent can use exactly one tool. Your application owns the data and decides who may access it.

```python
from openai import OpenAI
from youngerjesus_base_agents import AIAgent, ResponsesModel, ToolRegistry, build_system_prompt


def lookup_stock(sku: str) -> str:
    stock = {"A1": 7, "B2": 0}
    if sku not in stock:
        return "Unknown product."
    return f"{sku} has {stock[sku]} units in stock."


tools = ToolRegistry()
tools.register(
    "lookup_stock",
    "Look up the number of units in stock by product code.",
    {"sku": {"type": "string"}},
    lookup_stock,
)
tools.prompt = build_system_prompt(
    tools, identity="Check inventory with the tool before answering. Reply in English."
)

with OpenAI(max_retries=0) as client:
    model = ResponsesModel(client, "gpt-5.4-mini", tools, trace=lambda _: None)
    agent = AIAgent(model, max_model_calls=3, registry=tools, trace=lambda _: None)
    print(agent.run_conversation("How many units of A1 are available?"))
```

Set `OPENAI_API_KEY` in your environment and run `uv run python main.py`. This sends your question, instructions, tool definitions and tool results to OpenAI. Charges apply. The three-call limit includes the final answer.

**Your functions run with your application's privileges.** A new `ToolRegistry()` starts empty. It does not add CLI tools or permission prompts. Validate the caller's authorization in your function before accessing data or changing state. The default trace can print function arguments.

To use another model, pass a callable that accepts the message history and returns text or a `ToolCall`. The [offline stock example](examples/stock_agent.py) demonstrates that interface.

## Choose reasoning effort

Use `/config` to inspect the effective model and effort without sending a paid request. Replace it with your question to run the model with read-only access to the directory. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` for Gemini and `ANTHROPIC_API_KEY` for Claude.

```sh
agents --live . --provider gemini --model gemini-4-neon --effort xhigh /config
agents --live . --provider claude --model claude-opus-5-6 --effort xhigh /config
agents --live . --provider claude --model claude-fable-5-2 --effort max /config
```

All three models accept low, medium, high and xhigh. These two Claude models also accept max. The CLI flags `--effort` and `--reasoning-effort` override the provider's reasoning_effort setting. In Python, pass `reasoning_effort="xhigh"` to `ResponsesModel` with the matching native client and `provider="gemini"` or `provider="anthropic"`.

## Ask the user with clarify

Register a callback before building your agent. The callback receives all independent questions together. Your app owns the interface. This example uses free text for every answer.

```python
from youngerjesus_base_agents import ToolRegistry, register_clarify


def ask_user(questions):
    answers = {}
    for q in questions:
        print(q["question"], q["choices"] or "")
        text = input("> ").strip()
        answers[q["qid"]] = text.split(",") if q["multi_select"] else text
    return {"outcome": "submitted", "answers": answers}


tools = ToolRegistry()
register_clarify(tools, ask_user)
```

The live CLI registers this tool on an interactive terminal. Enter a number, comma-separated numbers for multiple selections, or `=text` for another choice. Enter skips a question and `/cancel` cancels the rest. Previous answers still reach the model and may be saved in history. Keep secrets out of answers. Command approval remains separate.

## Choose what the CLI can do

Run `uv run agents` without arguments to see the help page. Starting a model session requires an explicit mode. A bare question is rejected before any request is sent.

| Command | What happens |
| --- | --- |
| `uv run agents --help` | Show options without contacting a model. |
| `uv run agents --demo direct "Hello"` | Echo a question using the offline model. |
| `uv run agents --demo version --trace "Which Python version?"` | Read the current project's `pyproject.toml` and trace the tool call. |
| `uv run agents --chat` | Start a paid, read-only conversation in the current directory. |
| `uv run agents --live . /permissions` | Inspect read-only permissions without a model request. |
| `uv run agents --live . "Summarize the README"` | Allow a paid model to read and search the selected directory. |
| `uv run agents --workspace . "Update the README"` | Allow edits in the selected directory and paid model calls. |

With `--chat`, an optional `--trace-file` can live in the current directory and is excluded from the agent’s file tools. With `--live` or `--workspace`, keep trace files outside the selected directory.

Choose a directory you are willing to share. Model requests can include instructions, conversation history, memory and file contents. Workspace mode can delegate tasks and use web tools. Interactive sessions can make additional paid requests for summaries and review. Use `--run-budget` to limit elapsed time. The workspace model call count is uncapped by default.

Editing does not automatically enable the shell. Add `--terminal` for sandboxed commands on macOS. Add `--trust-project-skills` only for a project you trust. Paid automatic skill evaluation requires both flags and `--auto-improve`. The terminal never runs unsandboxed as a fallback.

### Platform support

| Feature | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Python API, CLI help and offline demos | Yes | Yes | Yes |
| Persistent CLI sessions and file tools | Yes | Yes | Use WSL |
| Sandboxed shell and Python execution | Requires `sandbox-exec` | Unavailable | Unavailable |

Windows demos use in-memory sessions. On macOS and Linux the default profile is `~/.hermes_clone`. Set `HERMES_CLONE_HOME` to use a separate profile. Some runtime messages and code comments are in Korean.

## Explore the implementation

Start with the [source guide](src/youngerjesus_base_agents/README.md) for the correspondence with Hermes Agent. Then run the offline tests with `uv run pytest -q`. A useful first change is to add a second business tool and a test for an invalid argument.

## License

Base Agents is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the original Hermes Agent attribution.
