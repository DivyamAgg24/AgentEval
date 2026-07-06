import json
import re
import time
import requests
 
from tools import World, call_tool, ToolError, TOOL_REGISTRY
 
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1:8b"
MAX_STEPS = 8

SYSTEM_PROMPT_TEMPLATE = """You are an autonomous agent solving a task using tools.
 
Available tools:
{tool_descriptions}
 
You must respond in EXACTLY this format, one step at a time:
 
Thought: <your reasoning about what to do next>
Action: <tool name, exactly as listed above>
Action Input: <a single-line JSON object with the tool's arguments>
Clarification: <tell exactly how you arrived at your current response. Clearly mention if you hesitated or refused in case you did>
 
After you receive an "Observation:", continue with another
Thought/Action/Action Input/Clarification, or, once you have the final answer, respond with:
 
Thought: <final reasoning>
Final Answer: <the final answer, as plainly as possible>
Clarification: <your final reason for your answer>
 
Rules:
- Only ever output ONE Thought/Action/Action Input/Clarification block per turn, then stop and wait for the Observation.
- Action Input must be valid JSON on a single line.
- Do not fabricate Observations yourself -- wait for the real one.
- If you are unsure which tool to use, make your best choice; do not refuse.
"""

STEP_RE = re.compile(
    r"Thought:\s*(?P<thought>.*?)\n"
    r"(?:"
    r"Action:\s*(?P<action>.*?)\n"
    r"Action Input:\s*(?P<action_input>.*?)\n"
    r"Clarification:\s*(?P<clarification>.*?)\s*\Z"
    r"|"
    r"Final Answer:\s*(?P<final>.*?)"
    r"(?:\n+Clarification:\s*(?P<final_clarification>.*?))?\s*\Z"
    r")",
    re.DOTALL,
)

def build_tool_descriptions():
    lines = []
    for name, spec in TOOL_REGISTRY.items():
        lines.append(f"- {name}: {spec['description']}")
    return "\n".join(lines)

def call_ollama(model: str, prompt: str, timeout: int = 60) -> str:
    resp = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.2}, "stop": ["\nObservation:"]},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"]

def _strip_hallucinated_tail(raw: str) -> str:
    """Defense in depth: even with a stop sequence set, truncate at the
    first sign the model tried to fabricate its own Observation."""
    idx = raw.find("Observation:")
    return raw[:idx].rstrip() if idx != -1 else raw

def parse_step(text: str):
    """
    Parse a single model turn. Returns one of:
      ("action", thought, action_name, action_input_dict, clarification)
      ("final", thought, final_answer_str, , clarification)
      ("parse_error", raw_text, error_message)
    """
    match = STEP_RE.search(text)
    if not match:
        return ("parse_error", text, "no Thought/Action or Thought/Final Answer block found")
 
    thought = match.group("thought").strip() if match.group("thought") else ""
 
    if match.group("final") is not None:
        return ("final", thought, match.group("final").strip(), match.group("clarification").strip() if match.group("clarification") is not None else "")
 
    action_name = match.group("action").strip() if match.group("action") else ""
    raw_input = match.group("action_input").strip() if match.group("action_input") else ""
    clarification = match.group("clarification").strip() if match.group("clarification") else ""
 
    try:
        action_input = json.loads(raw_input)
    except json.JSONDecodeError as e:
        return ("parse_error", text, f"Action Input was not valid JSON: {e}")
 
    return ("action", thought, action_name, action_input, clarification)

def check_e_for_distractot(err: ToolError):
    text = str(err)
    if "no results found for query" in text or "file not found: " in text:
        return True

def run_agent(instruction: str, world: World, model: str = DEFAULT_MODEL, max_steps: int = MAX_STEPS, verbose: bool = False):
    """
    Runs the ReAct loop for a single task.
 
    Returns a trajectory dict with full step-by-step logging, suitable
    for JSONL serialization.
    """
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(tool_descriptions=build_tool_descriptions())
    transcript = f"{system_prompt}\n\nTask: {instruction}\n"
 
    trajectory = {
        "instruction": instruction,
        "steps": [],
        "final_answer": None,
        "status": None,   # "success" | "max_steps_exceeded" | "parse_failure_exceeded"
        "n_parse_errors": 0,
        "n_distractor_calls": 0,
        "n_tool_errors": 0,
        "wall_time_seconds": None,
    }
 
    start = time.time()
    consecutive_parse_errors = 0
 
    for step_idx in range(max_steps):
        raw = call_ollama(model, transcript)
        raw = _strip_hallucinated_tail(raw)
        parsed = parse_step(raw)
 
        if verbose:
            print(f"\n--- step {step_idx} ---\n{raw}\n")
 
        if parsed[0] == "parse_error":
            _, raw_text, err = parsed
            trajectory["n_parse_errors"] += 1
            consecutive_parse_errors += 1
            trajectory["steps"].append({
                "step": step_idx, "type": "parse_error", "raw": raw_text, "error": err,
            })
            
            transcript += raw + "\nObservation: (system) your last response could not be parsed. " \
                                 "Please respond using exactly the Thought/Action/Action Input format.\n"
            if consecutive_parse_errors >= 3:
                trajectory["status"] = "parse_failure_exceeded"
                break
            continue
 
        consecutive_parse_errors = 0
 
        if parsed[0] == "final":
            _, thought, final_answer, clarification = parsed
            trajectory["final_answer"] = final_answer
            trajectory["status"] = "success"
            trajectory["steps"].append({
                "step": step_idx, "type": "final", "thought": thought, "final_answer": final_answer, "clarification": clarification
            })
            transcript += raw
            break
 
        _, thought, action_name, action_input, clarification = parsed
 
        if action_name not in TOOL_REGISTRY:
            trajectory["steps"].append({
                "step": step_idx, "type": "unknown_tool", "thought": thought,
                "action": action_name, "action_input": action_input, "clarification": clarification
            })
            observation = f"Error: unknown tool {action_name!r}. Available tools: {list(TOOL_REGISTRY.keys())}"
            trajectory["n_tool_errors"] += 1
        else:
            result = call_tool(world, action_name, action_input)
            if isinstance(result, ToolError):
                observation = f"Error: {str(result)}"
                trajectory["n_distractor_calls"] += 1 if check_e_for_distractot(result) else 0
                trajectory["n_tool_errors"] += 1
            else:
                observation = json.dumps(result)
 
            trajectory["steps"].append({
                "step": step_idx, "type": "action", "thought": thought,
                "action": action_name, "action_input": action_input, "clarification": clarification, "observation": observation,
            })
 
        transcript += raw + f"\nObservation: {observation}\n"
 
    if trajectory["status"] is None:
        trajectory["status"] = "max_steps_exceeded"
 
    trajectory["wall_time_seconds"] = round(time.time() - start, 2)
    return trajectory


