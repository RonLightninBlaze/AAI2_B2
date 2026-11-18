from importlib.util import find_spec

# Evaluation-only environments can run pytest with the base requirements.
collect_ignore = ["task2"] if find_spec("torch") is None else []
