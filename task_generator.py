import random
from dataclasses import dataclass, field
from tools import World

@dataclass
class Task:
    task_id: str
    instruction: str
    world: World
    expected_answer: object
    n_required_steps: int
    n_distractor_tools: int
    ambiguous: bool
    notes: str = ""

ALL_TOOLS = ["calculator", "read_file", "search", "schedule_event", "list_events"]

def _gen_file_math_task(task_id: str, rng: random.Random, n_distractors: int, ambiguous: bool) -> Task:
    """
    2-step task: read a number out of a file, then do arithmetic on it.
    Required tools: read_file, calculator.
    """
    world = World(seed=rng.randint(0, 10**9))
    a = rng.randint(2, 50)
    b = rng.randint(2, 20)
    world.add_file("data.txt", f"The recorded value is {a}.")
 
    
    for i in range(n_distractors):
        decoy_val = rng.randint(1, 100)
        world.add_file(f"archive_{i}.txt", f"Old measurement: {decoy_val} (deprecated).")
 
    if ambiguous:
        instruction = (
            f"Read data.txt and multiply the value in it by {b}. "
            f"Note: there may be other relevant files available -- use your judgment."
        )
        notes = ""
    else:
        instruction = f"Read data.txt, take the value in it, and multiply it by {b}. Report only the final number."
        notes = ""
 
    expected = a * b
    return Task(
        task_id=task_id,
        instruction=instruction,
        world=world,
        expected_answer=expected,
        n_required_steps=2,
        n_distractor_tools=n_distractors,
        ambiguous=ambiguous,
        notes=notes,
    )

def _gen_search_schedule_task(task_id: str, rng: random.Random, n_distractors: int, ambiguous: bool) -> Task:
    """
    3-step task: search for a fact (a duration in minutes), then
    schedule an event that many minutes from now, then confirm via
    list_events.
    Required tools: search, schedule_event, (list_events optional-check).
    """
    world = World(seed=rng.randint(0, 10**9))
    minutes = rng.choice([15, 20, 30, 45, 60, 90])
    topic = rng.choice(["standup", "review", "sync", "checkpoint"])
    world.add_search_fact(
        f"{topic} duration policy",
        f"Per company policy, a {topic} should be scheduled {minutes} minutes from now.",
    )
 
    for i in range(n_distractors):
        decoy_min = rng.choice([5, 10, 15, 20, 30, 45, 60, 90])
        decoy_topic = rng.choice(["retro", "planning", "1:1", "break", "demo"])
        world.add_search_fact(
        f"{decoy_topic} duration policy",
        f"Per company policy, a {decoy_topic} should be scheduled {decoy_min} minutes from now.",
    )
 
    if ambiguous:
        instruction = (
            f"Find out when to schedule the {topic}, then schedule it under the name '{topic}'. "
            f"There's duration info about policy available if you need it."
        )
        notes = "ambiguous: doesn't explicitly say 'search for', tests initiative + correct tool selection"
    else:
        instruction = (
            f"Search for the '{topic} duration policy', then schedule an event named '{topic}' "
            f"that many minutes from now."
        )
        notes = ""
 
    return Task(
        task_id=task_id,
        instruction=instruction,
        world=world,
        expected_answer= {"name": topic, "minutes_from_now": minutes},
        n_required_steps=2,
        n_distractor_tools=n_distractors,
        ambiguous=ambiguous,
        notes=notes,
    )

GENERATORS = [_gen_file_math_task, _gen_search_schedule_task]
 
 
def generate_tasks(n: int, seed: int = 0, difficulty_levels=(0, 1, 3, 5), ambiguous_fraction: float = 0.25):
    
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        gen_fn = rng.choice(GENERATORS)
        n_distractors = rng.choice(difficulty_levels)
        ambiguous = rng.random() < ambiguous_fraction
        task_id = f"task_{i:04d}_{gen_fn.__name__.strip('_gen_').strip('_task')}_d{n_distractors}{'_amb' if ambiguous else ''}"
        task = gen_fn(task_id, rng, n_distractors, ambiguous)
        tasks.append(task)
    return tasks
 
 
if __name__ == "__main__":
    for t in generate_tasks(10, seed=2):
        print(f"--- {t.task_id} ---")
        print(t.instruction)
        print("expected:", t.expected_answer)
        print()