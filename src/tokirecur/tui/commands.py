"""The chat TUI's commands, in one list.

Every slash command and every action a person can reach lives here
once: its name, its aliases, what it does, the key it is bound to and the
key of the handler that runs it. `/help` is generated from this list and
so is the Ctrl+K command palette, so a command cannot exist in one and be
missing from the other.

The handler key ``foo`` names the app's ``cmd_foo(arg)`` coroutine.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    name: str  # the slash form, with the slash: "/mode"
    key: str  # the handler: TokiApp.cmd_<key>(arg)
    description: str
    aliases: tuple[str, ...] = ()
    usage: str = ""  # the argument, as shown: "[raw|cached|compare]"
    shortcut: str = ""  # the key binding, as shown: "Ctrl+L"

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    @property
    def signature(self) -> str:
        return f"{self.name} {self.usage}".strip()


COMMANDS: tuple[Command, ...] = (
    Command("/help", "help", "Show every command and key", aliases=("/?",)),
    Command("/raw", "raw", "Send straight to the model, no cache", shortcut="Ctrl+1"),
    Command("/cached", "cached", "Reuse the cached prefix of earlier turns", shortcut="Ctrl+2"),
    Command("/compare", "compare", "Run raw and cached side by side", shortcut="Ctrl+3"),
    Command(
        "/mode", "mode", "Show or set the mode", usage="[raw|cached|compare]",
    ),
    Command("/clear", "clear", "Delete the saved conversation", shortcut="Ctrl+L"),
    Command(
        "/session", "session", "Show or set the cache session id", usage="[id]",
    ),
    Command(
        "/session-new", "session_new", "Start a new cache session",
        aliases=("/newsession",), shortcut="Ctrl+U",
    ),
    Command("/sidebar", "toggle_sidebar", "Show or hide the sidebar", shortcut="Ctrl+B"),
    Command("/info", "toggle_info", "Show or hide the metrics panel", shortcut="F2"),
    Command(
        "/thinking", "toggle_reasoning", "Expand or fold the model's reasoning",
        shortcut="Ctrl+O",
    ),
    Command("/precision", "precision", "Check that cached output matches raw", shortcut="Ctrl+P"),
    Command("/metrics", "metrics", "Read the daemon's live counters"),
    Command("/slots", "slots", "List the daemon's cache slots"),
    Command("/reset", "reset", "Reset the daemon's cache"),
    Command("/reprobe", "reprobe", "Check the backends again", shortcut="Ctrl+R"),
    Command(
        "/max_tokens", "max_tokens", "Show or set the reply token budget",
        aliases=("/maxtokens",), usage="[64-8192]",
    ),
    Command(
        "/next-max-tokens", "cycle_max_tokens", "Step the token budget through presets",
        shortcut="Ctrl+T",
    ),
    Command("/stop", "stop", "Stop the response in progress", shortcut="Esc"),
    Command("/quit", "quit", "Leave the chat", aliases=("/exit",), shortcut="Ctrl+C"),
)

#: Keys with no command: they move the view, not the conversation.
SCROLL_KEYS = "PgUp / PgDn scroll · Home / End jump"


def iter_names() -> Iterator[str]:
    for command in COMMANDS:
        yield from command.names


def find(name: str) -> Command | None:
    """The command a typed slash word (any alias, any case) refers to."""
    word = name.lower()
    for command in COMMANDS:
        if word in command.names:
            return command
    return None


def help_text() -> str:
    """`/help`: every command, once, with its alias and its key."""
    rows = []
    for command in COMMANDS:
        label = command.signature
        if command.aliases:
            label += " (" + ", ".join(command.aliases) + ")"
        key = f"  [{command.shortcut}]" if command.shortcut else ""
        rows.append(f"{label:<34}{command.description}{key}")
    rows.append(f"{'':<34}{SCROLL_KEYS}")
    rows.append(f"{'Ctrl+K':<34}Open the command palette")
    return "\n".join(rows)
