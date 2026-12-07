"""The thinking level a model call asks for (`chat_template_kwargs.reasoning_effort`).

One decision point for the three drivers:

  REASONING_EFFORT_OVERRIDE   the level of every call; unset means "high", as in the published runs
  SELECT_REASONING_EFFORT     when set, the level of the feature-selection calls only (Dynamic Feature Selection: the
                              call that names the context keys to keep). The answer calls keep the level above.

A feature-selection call is known by its system prompt, which the three selection prompt builders open the same way.
"""
import os

SELECTION_OPENING = "select the most relevant key paths"


def is_selection(messages) -> bool:
    """Whether these chat messages are a feature-selection request."""
    for m in messages or ():
        if isinstance(m, dict) and m.get("role") == "system":
            c = m.get("content")
            text = c if isinstance(c, str) else " ".join(str(p.get("text", "")) for p in c or () if isinstance(p, dict))
            return SELECTION_OPENING in text
    return False


def effort(messages=None) -> str:
    """The level for a call with these messages."""
    select = os.environ.get("SELECT_REASONING_EFFORT")
    if select and is_selection(messages):
        return select
    return os.environ.get("REASONING_EFFORT_OVERRIDE", "high")
