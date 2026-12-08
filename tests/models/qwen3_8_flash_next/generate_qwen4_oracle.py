"""Generate tests/models/qwen3_8_flash_next/fixtures/qwen4_oracle.json.

The fixture holds the jinja2 ground-truth renders of the Slice B acceptance
conversations (gap-investigation.md §9-B), produced from the artifact's own
template (tools/chat_templates/qwen4_35b.jinja) with HF `tojson` semantics
(`sort_keys=False`, `ensure_ascii=False`, json.dumps default separators).
test_qwen4_oracle.cpp renders the same conversations through the compiled
renderer and compares byte-identically.

Run inside the tool-eval-bench environment (needs jinja2 + TEB's
UNIVERSAL_TOOLS), e.g.:

    python3 tests/models/qwen3_8_flash_next/generate_qwen4_oracle.py

Do not hand-edit the committed fixture; regenerate it.
"""
import json
import sys

sys.path.insert(
    0, "/home/barista/.local/share/uv/tools/tool-eval-bench/lib/python3.11/site-packages"
)
from jinja2 import Environment  # noqa: E402
from tool_eval_bench.domain.tools import (  # noqa: E402
    BENCHMARK_REFERENCE_DATE,
    BENCHMARK_REFERENCE_DAY,
    SYSTEM_PROMPT,
    UNIVERSAL_TOOLS,
)

HERE = __file__.rsplit("/", 2)[0]  # tests/models
TEMPLATE = HERE + "/../../tools/chat_templates/qwen4_35b.jinja"
OUT = HERE + "/qwen3_8_flash_next/fixtures/qwen4_oracle.json"

TEB_SYSMSG = {
    "role": "system",
    "content": (
        f"{SYSTEM_PROMPT}\n\nBenchmark context: today is {BENCHMARK_REFERENCE_DATE} "
        f"({BENCHMARK_REFERENCE_DAY}). Use this date for any relative time request."
    ),
}


def compile_template():
    env = Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, **{"ensure_ascii": False, **kw})
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    with open(TEMPLATE) as f:
        # `{% generation %}` only affects HF's assistant-token mask, never the text.
        source = (f.read()
                  .replace("{%- generation -%}", "")
                  .replace("{%- endgeneration -%}", ""))
        return env.from_string(source)


def render(template, messages, tools, enable_thinking=True):
    return template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        preserve_thinking=True,
        reasoning_effort=None,
    )


def case(messages, tools, enable_thinking=True):
    return {"messages": messages, "tools": tools, "enable_thinking": enable_thinking}


def build_cases(template):
    user_78 = "What is 7 times 8?"
    cases = {}

    # 1. The exact TEB turn-1 shape: TEB system prompt, all 12 tools, generation prompt.
    cases["teb_12_tools"] = case([TEB_SYSMSG, {"role": "user", "content": user_78}],
                                 list(UNIVERSAL_TOOLS))
    # 2. A single tool.
    cases["teb_1_tool"] = case([TEB_SYSMSG, {"role": "user", "content": user_78}],
                               [UNIVERSAL_TOOLS[0]])
    # 3. Assistant history with dict (and nested) tool-call arguments plus a tool result.
    history = [
        TEB_SYSMSG,
        {"role": "user", "content": "Get the weather in Berlin. Respond with ONLY valid JSON, "
                                    "keys: temp, condition, humidity. No other text."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_1",
             "function": {"name": "get_weather",
                          "arguments": {"location": "Berlin", "units": "celsius"}}},
            {"type": "function", "id": "call_2",
             "function": {"name": "calculator",
                          "arguments": {"expression": "7 * 8", "precision": 3,
                                        "flags": {"fast": True, "tags": ["a", "b"]}}}},
        ]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": '{"location": "Berlin", "temperature": 7, "condition": "Overcast", '
                    '"humidity": 82}'},
        {"role": "tool", "tool_call_id": "call_2", "content": "56"},
        {"role": "assistant", "content": '{"temp": 7, "condition": "Overcast", "humidity": 82}'},
        {"role": "user", "content": "Now do the same for Paris."},
    ]
    cases["dict_argument_history"] = case(history, list(UNIVERSAL_TOOLS))
    # 4. Leading/trailing whitespace in system, user, tool and assistant content. The template
    #    renders system/user/tool content verbatim and only trims assistant bodies/reasoning.
    whitespace = [
        {"role": "system", "content": "  be terse and precise \n"},
        {"role": "user", "content": "\n\tWhat is 7 times 8?  \n"},
        {"role": "assistant", "content": "  padded body \n", "reasoning_content": "  spaced reasoning \n"},
        {"role": "user", "content": "call the calculator"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_9",
             "function": {"name": "calculator", "arguments": {"expression": "7 * 8"}}}]},
        {"role": "tool", "tool_call_id": "call_9", "content": "  {\"result\": 56}  \n"},
        {"role": "user", "content": "thanks"},
    ]
    cases["whitespace_content"] = case(whitespace, list(UNIVERSAL_TOOLS))
    # 5. Reasoning history without tools.
    reasoning = [
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "  answer text \n", "reasoning_content": "  why not \n"},
        {"role": "user", "content": "Go on."},
    ]
    cases["reasoning_history"] = case(reasoning, None)
    # 6. No tools, thinking off.
    cases["no_tools_thinking_off"] = case([TEB_SYSMSG, {"role": "user", "content": "Hello there"}],
                                          None, enable_thinking=False)
    rendered = {}
    for name, spec in cases.items():
        rendered[name] = {
            "messages": spec["messages"],
            "tools": spec["tools"],
            "enable_thinking": spec["enable_thinking"],
            "expected": render(template, spec["messages"], spec["tools"], spec["enable_thinking"]),
        }
    return rendered


def main():
    template = compile_template()
    fixture = build_cases(template)
    with open(OUT, "w") as f:
        json.dump(fixture, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for name, spec in fixture.items():
        print(f"{name}: {len(spec['expected'])} bytes")


if __name__ == "__main__":
    main()
