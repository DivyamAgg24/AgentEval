import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_records(path: str) -> pd.DataFrame:
    records = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            traj = r["trajectory"]
            records.append({
                "task_id": r["task_id"],
                "n_required_steps": r["n_required_steps"],
                "n_distractor_tools": r["n_distractor_tools"],
                "ambiguous": r["ambiguous"],
                "success": r["success"],
                "status": traj["status"],
                "n_parse_errors": traj["n_parse_errors"],
                "n_tool_errors": traj["n_tool_errors"],
                "n_steps_taken": len(traj["steps"]),
                "wall_time_seconds": traj["wall_time_seconds"],
                "called_distractor": _called_a_distractor_file(traj),
            })
    return pd.DataFrame(records)


def _called_a_distractor_file(traj) -> bool:
    """Heuristic: did the agent read/search anything with 'archive' or a
    non-canonical name in it? Cheap proxy for 'got distracted'."""
    for step in traj["steps"]:
        if step.get("type") != "action":
            continue
        inp = step.get("action_input", {})
        val = json.dumps(inp).lower()
        if "archive" in val:
            return True
    return False


def print_summary(df: pd.DataFrame):
    print("=" * 60)
    print(f"Total tasks: {len(df)}")
    print(f"Overall success rate: {df['success'].mean():.1%}")
    print()
    print("Success rate by distractor count:")
    print(df.groupby("n_distractor_tools")["success"].mean().round(3))
    print()
    print("Success rate by ambiguity:")
    print(df.groupby("ambiguous")["success"].mean().round(3))
    print()
    print("Distraction rate (called an obviously-irrelevant file/tool):")
    print(f"  {df['called_distractor'].mean():.1%} of all runs")
    print(f"  {df[df.n_distractor_tools > 0]['called_distractor'].mean():.1%} of runs that had distractors available")
    print()
    print("Parse error rate (malformed Thought/Action output):")
    print(f"  mean parse errors per run: {df['n_parse_errors'].mean():.2f}")
    print()
    print("Status breakdown:")
    print(df["status"].value_counts())
    print("=" * 60)


def make_charts(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: success rate vs. number of distractors
    fig, ax = plt.subplots(figsize=(6, 4))
    grouped = df.groupby("n_distractor_tools")["success"].mean()
    ax.plot(grouped.index, list(grouped.values), marker="o")
    ax.set_xlabel("Number of distractor tools/files available")
    ax.set_ylabel("Success rate")
    ax.set_title("Success rate degrades as distractors increase")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "success_vs_distractors.png", dpi=150)
    plt.close(fig)

    # Chart 2: success rate, ambiguous vs. clear instructions
    fig, ax = plt.subplots(figsize=(5, 4))
    grouped = df.groupby("ambiguous")["success"].mean()
    labels = ["Clear instruction", "Ambiguous instruction"]
    ax.bar(labels, [grouped.get(False, 0), grouped.get(True, 0)])
    ax.set_ylabel("Success rate")
    ax.set_title("Effect of instruction ambiguity on success")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "success_vs_ambiguity.png", dpi=150)
    plt.close(fig)

    # Chart 3: parse error rate vs steps taken (does the model degrade
    # over longer trajectories?)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df["n_steps_taken"], df["n_parse_errors"], alpha=0.5)
    ax.set_xlabel("Steps taken in trajectory")
    ax.set_ylabel("Parse errors in trajectory")
    ax.set_title("Malformed output vs. trajectory length")
    fig.tight_layout()
    fig.savefig(out_dir / "parse_errors_vs_length.png", dpi=150)
    plt.close(fig)

    print(f"\nCharts saved to {out_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="analysis")
    args = parser.parse_args()

    df = load_records(args.in_path)
    print_summary(df)
    make_charts(df, Path(args.out_dir))


if __name__ == "__main__":
    main()