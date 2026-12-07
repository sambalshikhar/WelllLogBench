"""Where a model's reasoning ends and its reply begins, for a reply the model server did not split.

A reasoning model closes its reasoning with an end tag and writes its reply after it. A server with a reasoning parser
returns the two apart (`reasoning_content` and `content`). A server without one, or one whose parser misses the tag,
returns them together: K2-Horizon's server splits a reply at the high thinking level only. At medium the reasoning
arrives in `content`, closed by </ifm|think>; at low a reply the model reasoned about can arrive whole in the
reasoning field.

One decision point: `split` is what the trace transport (trace.py) and the page (ui/server.py) use.
"""

#: K2-Horizon's end of reasoning, at every thinking level.
K2_END = "</ifm|think>"
#: The end tags a reply is split at.
ENDS = (K2_END, "</think>", "</think_fast>")


def _last(text: str) -> tuple:
    """(position, tag) of the last end tag in the text; (-1, "") without one."""
    return max(((text.rfind(e), e) for e in ENDS), key=lambda x: x[0], default=(-1, ""))


def split(content: str, reasoning: str = "") -> tuple:
    """(reply, reasoning) with the reasoning out of the reply text.

    The reply is what follows the last end tag. A reply without a tag is left as it is; an empty reply whose text sits
    behind a tag in the reasoning field is taken from there."""
    content, reasoning = content or "", reasoning or ""
    at, tag = _last(content)
    if at >= 0:
        return content[at + len(tag):].lstrip("\n"), reasoning + content[:at]
    if not content.strip():
        at, tag = _last(reasoning)
        if at >= 0:
            return reasoning[at + len(tag):].lstrip("\n"), reasoning[:at]
    return content, reasoning
