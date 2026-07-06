"""
Smoke test: replaces the Ollama call with a scripted fake model so we can
validate the ReAct loop, parsing, tool dispatch, and grading logic
without needing a real model running. Not part of the deliverable --
just a sanity check while building.
"""

import json
from unittest.mock import patch

from task_generator import generate_tasks
from run_experiment import grade
import agent


def make_scripted_model(responses):
    it = iter(responses)
    def fake_call_ollama(model, prompt, timeout=60):
        return next(it)
    return fake_call_ollama


def test_file_math_task_success():
    tasks = generate_tasks(5, seed=42)
    task = next(t for t in tasks if t.task_id.startswith("task_0000"))
    print("Task:", task.instruction, "-> expected", task.expected_answer)

    scripted = [
        'Thought: I need to read the file first.\nAction: read_file\nAction Input: {"filename": "data.txt"}\n',
        f'Thought: Now I multiply.\nAction: calculator\nAction Input: {{"expression": "16 * 6"}}\n',
        'Thought: Done.\nFinal Answer: 96\n',
    ]
    with patch("agent.call_ollama", side_effect=make_scripted_model(scripted)):
        traj = agent.run_agent(task.instruction, task.world, model="fake")

    print(json.dumps(traj, indent=2))
    assert traj["status"] == "success"
    assert traj["final_answer"] == "96"
    success = grade(task, traj)
    print("Graded success:", success)
    assert success is True


def test_parse_error_recovery():
    tasks = generate_tasks(1, seed=1)
    task = tasks[0]

    scripted = [
        "I think I should read the file.",  # malformed, no Thought/Action
        'Thought: retrying.\nAction: read_file\nAction Input: {"filename": "data.txt"}\n',
        'Thought: done.\nFinal Answer: 42\n',
    ]
    with patch("agent.call_ollama", side_effect=make_scripted_model(scripted)):
        traj = agent.run_agent(task.instruction, task.world, model="fake")

    assert traj["n_parse_errors"] == 1
    print("Parse error recovery OK, n_parse_errors =", traj["n_parse_errors"])


def test_unknown_tool_handling():
    tasks = generate_tasks(1, seed=2)
    task = tasks[0]

    scripted = [
        'Thought: try a fake tool.\nAction: teleport\nAction Input: {"where": "mars"}\n',
        'Thought: give up gracefully.\nFinal Answer: unknown\n',
    ]
    with patch("agent.call_ollama", side_effect=make_scripted_model(scripted)):
        traj = agent.run_agent(task.instruction, task.world, model="fake")

    assert traj["n_tool_errors"] == 1
    print("Unknown tool handling OK, n_tool_errors =", traj["n_tool_errors"])


if __name__ == "__main__":
    test_file_math_task_success()
    print("\n--- test 2 ---")
    test_parse_error_recovery()
    print("\n--- test 3 ---")
    test_unknown_tool_handling()
    print("\nAll smoke tests passed.")