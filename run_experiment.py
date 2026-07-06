import argparse
import json
import re
from pathlib import Path

from task_generator import generate_tasks
from agent import run_agent, DEFAULT_MODEL


def _extract_number(text: str):
    """Pull the first number out of a free-text final answer."""
    if text is None:
        return None
    match = re.search(r"-?\d+(\.\d+)?", text.replace(",", ""))
    return float(match.group()) if match else None


def grade(task, trajectory) -> bool:
    expected = task.expected_answer

    if trajectory["status"] != "success" or trajectory["final_answer"] is None:
        for step in trajectory["steps"]:
            obs = step.get("observation")
            if not obs:
                continue
            try:
                result = json.loads(obs)
            except json.JSONDecodeError:
                continue
            if step.get("action") == "calculator" and isinstance(expected, (int, float)):
                if abs(result["result"] - expected) < 1e-6:
                    return True

            elif step["action"] == "schedule_event" and isinstance(expected, dict):
                events = task.world.events
                name = expected["name"]
                if name not in events:
                    return False
                from datetime import datetime, timedelta
                expected_dt = datetime(2026, 1, 1) + timedelta(minutes=expected["minutes_from_now"])
                return events[name] == expected_dt

    final = trajectory["final_answer"]

    if isinstance(expected, (int, float)):
        got = _extract_number(final)
        return got is not None and abs(got - expected) < 1e-6

    if isinstance(expected, dict):
        events = task.world.events
        name = expected["name"]
        if name not in events:
            return False
        from datetime import datetime, timedelta
        expected_dt = datetime(2026, 1, 1) + timedelta(minutes=expected["minutes_from_now"])
        return events[name] == expected_dt

    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="number of tasks to run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=str, default="logs/run.jsonl")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = generate_tasks(args.n, seed=args.seed, ambiguous_fraction=0.5)
    print(f"Generated {len(tasks)} tasks. Running against model={args.model}...")

    with open(out_path, "w") as f:
        for i, task in enumerate(tasks):
            print(f"[{i+1}/{len(tasks)}] {task.task_id} ... ", end="", flush=True)
            try:
                trajectory = run_agent(
                    task.instruction, task.world, model=args.model,
                    max_steps=args.max_steps, verbose=args.verbose,
                )
                success = grade(task, trajectory)
            except Exception as e:
                print(f"CRASHED: {e}")
                trajectory = {"status": "crashed", "error": str(e), "steps": [],
                            "final_answer": None, "n_parse_errors": 0,
                            "n_tool_errors": 0, "n_distractor_calls": 0,
                            "wall_time_seconds": None}
                success = False
            trajectory['status'] = "success" if success else trajectory["status"]
            print("PASS" if success else "FAIL", f"({trajectory['status']}, {trajectory['wall_time_seconds']}s)")

            record = {
                "task_id": task.task_id,
                "instruction": task.instruction,
                "n_required_steps": task.n_required_steps,
                "n_distractor_tools": task.n_distractor_tools,
                "ambiguous": task.ambiguous,
                "notes": task.notes,
                "expected_answer": task.expected_answer,
                "success": success,
                "trajectory": trajectory,
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nDone. Results written to {out_path}")


if __name__ == "__main__":
    main()