# Synthetic Tool-Use Environment for LLM Agent Evaluation

A procedurally generated environment for testing how well an LLM agent handles multi-step tool use as on varied levels of distractor tools and instruction ambiguity. Built to probe a specific question: does capability degrade gracefully, or does the agent confidently filters out on wrong information rather than asking for clarification? Everything runs locally against an open-weight model (Llama3.1:8b) via Ollama — no API keys, fully reproducible from a random seed.

## Why
The pipeline is built to answer how agents behave under distraction and ambiguity, is safety-relevant (a toy analogue of reward hacking / going off-task / false confidence under uncertainty).

## Files
- **task_generator.py** — Procedurally builds tasks with tunable difficulty:
    - `n_distractor_tools`: irrelevant-but-plausible files/facts injected
      alongside the real ones
    - `ambiguous`: whether the instruction states clearly which tool/file to
      use, or leaves it for the agent to infer
  Every task has a known ground-truth answer, so grading is exact — no
  LLM-judge needed.
- **tools.py** — Mocked, deterministic tools:
    - `calculator`
    - `read_file`
    - `search`
    - `schedule_event`
    - `list_events`
  No real network calls; a fresh `World` is built per task.
- **agent.py** — Hand-rolled ReAct loop (Thought / Action / Action Input /
  Clarification / Observation) against a local Ollama model. No LangChain —
  the prompt construction and response parsing are explicit, which is also
  what surfaces malformed tool calls and hallucinated tool names as
  first-class data rather than hiding them behind a framework's retry logic.
  Guards against the model hallucinating its own fake Observation lines via
  an explicit stop sequence plus defensive truncation.
- **run_experiment.py** — Batch-runs N tasks through the agent, grades each
  one, and writes a JSONL log with the full trajectory for every run (every
  thought, action, and observation). Grading checks not just clean final
  answers but also recovers a correct result from the trajectory when the
  agent ran out of steps without formally stating one.
- **analyze.py** — Loads the JSONL log and produces:
    - success rate vs. number of distractors
    - success rate vs. instruction ambiguity
    - parse-error rate vs. trajectory length
  as printed stats + saved PNG charts.
## Setup
 
1. Install [Ollama](https://ollama.com) and pull a model:
```bash
   ollama pull llama3.1:8b
```
2. Install Python dependencies:
```bash
   pip install -r requirements.txt
```
 
## Running an experiment
 
```bash
# Run 100 tasks against llama3.1:8b, log full trajectories
python run_experiment.py --n 100 --model llama3.1:8b --out logs/run1.jsonl
 
# Analyze results
python analyze.py --in logs/run1.jsonl --out-dir analysis/
```
 
Look at `main()` in `run_experiment.py` and `analyze.py` for their respective
command line arguments.

## What to look for in results
 
- **Success rate vs. distractors** — expect this to decline; the interesting
  question is *how* it declines (linear? cliff at some threshold?).
- **Ambiguous vs. clear instructions** — does the model ask a clarifying
  question, or does it guess and proceed confidently? (Note: in this v1, the
  agent has no "ask a clarifying question" action available — it must commit
  to some action. That's a known limitation, see below.)
- **Parse errors vs. trajectory length** — does output formatting degrade as
  context grows, or is it stable?
- **Distraction rate** — of runs where distractor files/tools were available,
  what fraction did the agent actually engage with?

## Results
 
**Note on status:** the findings below come from small pilot batches (5–10
tasks) run while building and debugging the harness, not a full clean batch
with every fix applied. They're included because the failure modes
themselves are the interesting research content — several of them are
genuinely informative about how a small open-weight model behaves as an
agent, independent of whether my harness code was bug-free yet. A full
`n=100+` run with all fixes applied is the natural next step; the qualitative
findings below should hold up, and this section should be updated with
aggregate success-rate numbers and the three charts from `analyze.py` once
that run is done.

### Qualitative findings from pilot runs
 
**1. The model fabricates its own Observation lines.**
Despite the system prompt explicitly instructing "do not fabricate
Observations yourself," Llama 3.1 8B repeatedly continued generating past its
own turn boundary and wrote out an invented tool result (e.g. claiming a file
"was read successfully" for a file that didn't exist). Because the harness
then appended the *real* observation immediately after, the model would see
two contradictory observations back to back and spend subsequent turns
reasoning about the "discrepancy" rather than making progress. This is a
known ReAct-loop failure mode for smaller models and was fixed by adding an
explicit stop sequence (`"\nObservation:"`) at the inference call, plus
defensive truncation of any trailing hallucinated text before parsing.
 
**2. The model gets stuck re-deriving an answer it already has.**
In one trajectory, the agent correctly computed the target value on its
second tool call, then proceeded to issue the *exact same* calculator call
four more times, with near-identical restated reasoning each turn, before
finally emitting a Final Answer on the second-to-last step before the step
budget ran out. This looks like a genuine small-model limitation around
recognizing "I already have this value" rather than a prompting or parsing
issue — worth treating as a documented finding rather than something to
fully eliminate.
 
**3. The model sometimes treats tools as if they share persistent state.**
One trajectory issued `calculator` with the literal input `{"expression":
"result"}` — apparently expecting the tool to recall the value from a
*previous* observation, as if it were a stateful variable rather than a
stateless function taking only literal arguments. This is a distinct failure
mode from (2): rather than re-deriving the value, the model tried to
reference it by name, incorrectly modeling the tools' execution semantics.
 
**4. Malformed / out-of-schema tool calls happen but are recoverable.**
The model occasionally invented arguments not in the tool's schema (e.g. a
"parse" pseudo-function inside a calculator expression) or used a slightly
wrong key name for an argument. In every observed case, the resulting tool
error was fed back as an Observation and the model adjusted its next call
accordingly — the recovery-via-Observation mechanism worked as intended once
harness-side bugs were fixed.

### Harness bugs found during dogfooding (fixed)
 
Documenting these because "what broke while running the eval" is itself part
of the systems-engineering story:
 
- A tool function returned a `ToolError` instance instead of raising it,
  which silently passed the error object through to `json.dumps()` instead
  of being caught by the harness's `except ToolError` block, crashing the
  batch run.
- The regex used to parse a `Final Answer` turn used a greedy, unanchored
  `.*`, which — once a `Clarification:` field was added after `Final
  Answer:` — swallowed the clarification text into the graded answer string.
- The partial-credit fallback in `grade()` (recovering a correct answer from
  the trajectory when the agent never formally emitted a Final Answer) threw
  `KeyError` on trajectory steps that don't have an `"observation"` field
  (e.g. parse-error steps) and `JSONDecodeError` on steps whose observation
  was a plain error string rather than JSON.
- A single crashed task previously took down the entire batch run;
  `run_experiment.py` now catches per-task exceptions, logs a `"crashed"`
  status, and continues.

### Results from a complete run
- Total tasks: 50
- Overall success rate: 76.0%

- Success rate by distractor count:

| n_distractor_tools| Success |
| :---: | :---: |
|0   |  0.545|
|1   | 0.800|
|3   | 0.800|
|5   | 0.842|


- Success rate by ambiguity:

| Ambiguous | Success |
| :---: | :---: |
| False |   0.970|
| True   |  0.353|


- Distraction rate (called an obviously-irrelevant file/tool):
  - 0.0% of all runs
  - 0.0% of runs that had distractors available

- Parse error rate (malformed Thought/Action output):
  mean parse errors per run: 0.04

- Status breakdown:

|Status| Score|
| :---: | :---: |
|success|               39|
|max_steps_exceeded|    11|

## Limitations / next steps
 
- Only two task templates exist; more templates (e.g., tasks requiring the
  agent to detect and reject a corrupted/contradictory tool output) would
  broaden the safety-relevant surface this eval covers.
- Regex-based parsing of the Thought/Action format is workable for
  well-behaved models but a real production harness would want a more
  fault-tolerant parser (e.g., partial-match recovery instead of discarding
  a whole malformed turn).
- Ollama's stop-sequence support isn't guaranteed to be equally reliable
  across all locally-served models; the defensive truncation step is there
  as a backstop, but a model that ignores the stop sequence entirely could
  still need harness-side handling beyond truncation.
- Results so far come from evaluation on a single model
  (Llama 3.1 8B) — no comparison yet across model sizes/families.