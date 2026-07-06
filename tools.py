import random
from datetime import datetime, timedelta

class ToolError(Exception):
    pass

class World():
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.files = {}
        self.events = {}
        self.search_index = {}

    def add_file(self, name, data):
        self.files[name] = data

    def add_search_fact(self, query, fact):
        self.search_index[query] = fact

def calculator(world: World, args: dict):
    """args: {"expression": "12 * 4"}"""
    expr = args.get("expression")
    if not expr:
        return ToolError("Calculator requires an 'expression' argument")
    allowed = set("1234567890+-*/(). ")
    if not set(expr) <= allowed:
        return ToolError(f"Expression contains non allowed characters: {expr!r} ")
    try:
        return {"result": eval(expr, {"__builtint__": {}}, {})}
    except Exception as e:
        return ToolError(f"Failed to evaluate expression: {e}")
    
def read_file(world: World, args: dict):
    """args: {"file": "name.py"}"""
    file = args.get("file")
    if file not in world.files:
        return ToolError(f"file not found: {file!r}. Available files: {list(world.files.keys())}")
    return {"contents": world.files[file]}

def search(world: World, args: dict):
    """args: {"query": "review"}"""
    query = args.get("query")
    if query in world.search_index:
        return {"result": world.search_index[query]}
    for k, v in world.search_index.items():
        if query and (query.lower() in k.lower() or k.lower() in query.lower()):
            return {"result": v}
    return ToolError(f"no results found for query: {query!r}")

def schedule_event(world: World, args: dict):
    """args: {"name": "meeting", "minutes_from_now": 30}"""
    name = args.get("name")
    minutes = args.get("minutes_from_now")
    if name is None or minutes is None:
        return ToolError("schedule_event requires 'name' and 'minutes_from_now'")
    try:
        minutes = float(minutes)
    except (TypeError, ValueError):
        return ToolError(f"minutes_from_now must be numeric, got {minutes!r}")
    when = datetime(2026, 1, 1) + timedelta(minutes=minutes)
    world.events[name] = when
    return {"scheduled": name, "at": when.isoformat()}

def list_events(world: World, args: dict):
    return {"events": {k: v.isoformat() for k, v in world.events.items()}}


TOOL_REGISTRY = {
    "calculator": {
        "fn": calculator,
        "description": "Evaluate a basic arithmetic expression. Args: {\"expression\": str}",
    },
    "read_file": {
        "fn": read_file,
        "description": "Read the contents of a file by name. Args: {\"file\": str}",
    },
    "search": {
        "fn": search,
        "description": "Search for a fact by query string. Args: {\"query\": str}",
    },
    "schedule_event": {
        "fn": schedule_event,
        "description": "Schedule an event N minutes from now. Args: {\"name\": str, \"minutes_from_now\": number}",
    },
    "list_events": {
        "fn": list_events,
        "description": "List all currently scheduled events. Args: {} (no arguments needed)",
    },
}

def call_tool(world: World, name: str, args: dict):
    if name not in TOOL_REGISTRY:
        return ToolError(f"unknown tool: {name!r}. Available tools: {list(TOOL_REGISTRY.keys())}")
    return TOOL_REGISTRY[name]["fn"](world, args)