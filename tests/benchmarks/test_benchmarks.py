"""CPU benchmarks of the work mini-swe-agent does around each LM call.

Run them with CodSpeed: `pytest tests/benchmarks --codspeed`. Without `--codspeed`, each benchmark runs once as a test.
LM calls and command execution are replaced by canned responses, so only the agent's own code is measured.
"""

import json

import litellm
import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from minisweagent.models.utils.actions_text import parse_regex_actions
from minisweagent.models.utils.actions_toolcall import format_toolcall_observation_messages
from minisweagent.models.utils.content_string import get_content_string

MODEL_NAME = "anthropic/claude-sonnet-4-5-20250929"
N_STEPS = 30
REASONING = "I need to look at the relevant source files before changing anything. " * 8
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def _command(i: int) -> str:
    return SUBMIT if i == N_STEPS - 1 else f"nl -ba src/module_{i}.py | sed -n '1,120p'"


def _output(i: int) -> str:
    if i == N_STEPS - 1:
        return "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ndiff --git a/src/module.py b/src/module.py\n"
    n_lines = 600 if i % 10 == 5 else 60  # every 10th output exceeds the 10k-character truncation threshold
    return "".join(f"{j:6d}\tdef function_{i}_{j}(value):  # returns value * {j}\n" for j in range(n_lines))


def _response(i: int, *, toolcall: bool) -> litellm.ModelResponse:
    if toolcall:
        args = json.dumps({"command": _command(i)})
        message = {
            "role": "assistant",
            "content": REASONING,
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": args}}],
        }
    else:
        message = {"role": "assistant", "content": f"THOUGHT: {REASONING}\n\n```mswea_bash_command\n{_command(i)}\n```"}
    return litellm.ModelResponse(
        model=MODEL_NAME,
        choices=[{"index": 0, "finish_reason": "tool_calls" if toolcall else "stop", "message": message}],
        usage={"prompt_tokens": 2000 + 500 * i, "completion_tokens": 150, "total_tokens": 2150 + 500 * i},
    )


class ReplayLitellmModel(LitellmModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.responses = [_response(i, toolcall=True) for i in range(N_STEPS)]

    def _query(self, messages, **kwargs):
        return self.responses[sum(m.get("role") == "assistant" for m in messages)]


class ReplayLitellmTextbasedModel(LitellmTextbasedModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.responses = [_response(i, toolcall=False) for i in range(N_STEPS)]

    def _query(self, messages, **kwargs):
        return self.responses[sum(m.get("role") == "assistant" for m in messages)]


class ReplayEnvironment(LocalEnvironment):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.outputs = {_command(i): _output(i) for i in range(N_STEPS)}

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        output = {"output": self.outputs[action["command"]], "returncode": 0, "exception_info": ""}
        self._check_finished(output)
        return output


def _make_agent(config_name: str, model_class: type) -> DefaultAgent:
    config = get_config_from_spec(config_name)
    return DefaultAgent(
        model_class(model_name=MODEL_NAME, set_cache_control="default_end", **config["model"]),
        ReplayEnvironment(**config["environment"]),
        **config["agent"],
    )


@pytest.fixture(scope="module")
def trajectory() -> list[dict]:
    agent = _make_agent("mini", ReplayLitellmModel)
    agent.run("Fix the off-by-one error in `function_3_7`.")
    return agent.messages


@pytest.mark.parametrize(
    ("config_name", "model_class"),
    [("mini", ReplayLitellmModel), ("mini_textbased", ReplayLitellmTextbasedModel)],
    ids=["toolcall", "textbased"],
)
def test_agent_run(benchmark, config_name, model_class):
    agents = []

    def setup():
        agents.append(_make_agent(config_name, model_class))
        return (agents[-1], "Fix the off-by-one error in `function_3_7`."), {}

    result = benchmark.pedantic(DefaultAgent.run, setup=setup, rounds=3)
    assert result["exit_status"] == "Submitted"
    assert agents[-1].n_calls == N_STEPS


def test_litellm_prepare_messages_for_api(benchmark, trajectory):
    model = LitellmModel(model_name=MODEL_NAME, set_cache_control="default_end")
    prepared = benchmark(model._prepare_messages_for_api, trajectory[:-1])
    assert len(prepared) == len(trajectory) - 1
    assert prepared[-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert all("extra" not in m for m in prepared)


def test_litellm_process_response(benchmark, trajectory):
    model = ReplayLitellmModel(model_name=MODEL_NAME, set_cache_control="default_end")
    message = benchmark(model.query, trajectory[:12])
    assert message["extra"]["actions"][0]["command"] == _command(5)
    assert message["extra"]["cost"] > 0


@pytest.mark.parametrize("step", [4, 5], ids=["short_output", "truncated_output"])
def test_format_toolcall_observation(benchmark, step):
    template = get_config_from_spec("mini")["model"]["observation_template"]
    outputs = [{"output": _output(step), "returncode": 0, "exception_info": ""}]
    messages = benchmark(
        format_toolcall_observation_messages,
        actions=[{"command": _command(step), "tool_call_id": "call_1"}],
        outputs=outputs,
        observation_template=template,
    )
    assert ("elided_chars" in messages[0]["content"]) == (step == 5)


def test_parse_regex_actions(benchmark):
    content = _response(3, toolcall=False).choices[0].message.content
    actions = benchmark(
        parse_regex_actions,
        content,
        action_regex=r"```mswea_bash_command\s*\n(.*?)\n```",
        format_error_template="{{ error }}",
    )
    assert actions == [{"command": _command(3)}]


def test_get_content_string_trajectory(benchmark, trajectory):
    texts = benchmark(lambda: [get_content_string(m) for m in trajectory])
    assert SUBMIT in texts[-2]


def test_serialize_trajectory(benchmark, trajectory):
    """What `DefaultAgent.save` computes before writing the file, which happens after every step."""
    agent = _make_agent("mini", ReplayLitellmModel)
    agent.messages = trajectory
    data = benchmark(lambda: json.dumps(agent.serialize(), indent=2))
    assert json.loads(data)["info"]["exit_status"] == "Submitted"
