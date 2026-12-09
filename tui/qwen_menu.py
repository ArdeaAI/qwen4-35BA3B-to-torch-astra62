from contextlib import ExitStack

from pytatui import Color, Constraint, Direction, Frame, Layout, List, ListItem, ListState, MoveTo, Paragraph, Style, Terminal


def choose(title: str, labels: list[str], *, back: bool = True) -> int | None:
    accent = Style().fg(Color.cyan()).bold()
    items = List([ListItem(label) for label in labels]).highlight_symbol("› ").highlight_style(accent)
    state = ListState()
    state.select(0)
    hint = "↑/↓ Move   Enter/Space Select   " + ("Backspace Back   " if back else "") + "q Quit"
    layout = Layout(Direction.Vertical, [Constraint.length(1), Constraint.fill(1), Constraint.length(1)])
    origin: MoveTo | None = None

    def draw(frame: Frame) -> None:
        nonlocal origin
        origin = MoveTo(0, frame.area.y)
        header, choices, footer = layout.split(frame.area)
        frame.render_widget(Paragraph.from_string(title).style(Style().bold()), header)
        frame.render_stateful_list(items, choices, state)
        frame.render_widget(Paragraph.from_string(hint), footer)

    def restore_cursor() -> None:
        # Clearing an inline viewport can leave the cursor in its last column.
        if origin is not None:
            origin.execute()

    with ExitStack() as cleanup:
        cleanup.callback(restore_cursor)
        terminal = cleanup.enter_context(Terminal(inline_height=min(len(labels), 8) + 2))
        while True:
            terminal.draw(draw)
            key = terminal.poll_event(timeout_ms=250)
            if key is None:
                continue
            if key.ctrl and key.code == "c":
                raise KeyboardInterrupt
            if key.ctrl or key.alt:
                continue
            index = state.selected or 0
            match key.code:
                case "q":
                    raise SystemExit(0)
                case "Backspace" | "Esc" if back:
                    return None
                case "Up":
                    state.select(max(index - 1, 0))
                case "Down":
                    state.select(min(index + 1, len(labels) - 1))
                case "Enter" | " ":
                    return index
