"""Pure responsive-layout helpers used by the renderer and screenshot tests."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Viewport:
    x: int
    y: int
    width: int
    height: int


RectTuple = tuple[int, int, int, int]


@dataclass(frozen=True)
class ResponsiveLayout:
    width: int
    height: int
    safe: RectTuple
    header: RectTuple
    play_safe: RectTuple
    coach: RectTuple
    breath_status: RectTuple
    diagnostics: RectTuple
    intro: RectTuple
    menu_cards: tuple[RectTuple, RectTuple]
    menu_footer: RectTuple
    compact: bool
    font_small: int
    font_body: int
    font_big: int
    font_title: int


def letterbox_viewport(window_size, logical_size) -> Viewport:
    window_w, window_h = window_size
    logical_w, logical_h = logical_size
    scale = min(window_w / logical_w, window_h / logical_h)
    width = max(1, round(logical_w * scale))
    height = max(1, round(logical_h * scale))
    return Viewport((window_w - width) // 2, (window_h - height) // 2, width, height)


def clamp_overlay_position(x, y, width, height, bounds, margin=12):
    """Keep an overlay fully inside ``bounds`` with a consistent margin."""

    left, top, right, bottom = bounds
    min_x = left + margin
    min_y = top + margin
    max_x = max(min_x, right - margin - width)
    max_y = max(min_y, bottom - margin - height)
    return max(min_x, min(x, max_x)), max(min_y, min(y, max_y))


def game_hud_regions(width=1280, height=720):
    """Backward-compatible dictionary view of the responsive layout."""

    layout = responsive_layout(width, height)
    return {
        "header": layout.header,
        "coach": layout.coach,
        "breath_status": layout.breath_status,
        "play_safe": layout.play_safe,
    }


def responsive_layout(width: int, height: int) -> ResponsiveLayout:
    """Lay out UI by available space instead of scaling a fixed canvas."""

    compact = width < 1000 or height < 560
    scale = min(width / 1280.0, height / 720.0)
    margin = max(12, round(min(width, height) * 0.025))
    gap = max(8, round(margin * 0.65))
    safe = (margin, margin, width - margin, height - margin)
    header_h = 66 if compact else 86
    status_h = 56 if compact else 68
    header = (margin, margin, width - margin * 2, header_h)
    desired_status_w = 600 if compact else round(800 * max(1.0, scale))
    status_w = min(desired_status_w, width - margin * 2)
    breath_status = (width - margin - status_w, height - margin - status_h, status_w, status_h)
    coach_w = max(120, min(420, width - status_w - margin * 3))
    coach = (margin, height - margin - 14, coach_w, 10 if compact else 14)
    play_top = margin + header_h + gap
    play_bottom = breath_status[1] - gap
    play_safe = (margin, play_top, width - margin, play_bottom)
    diag_w = min(330, width - margin * 2)
    diagnostics = (margin, play_top, diag_w, 132 if compact else 154)
    intro_w = min(680, width - margin * 4)
    intro_h = 118 if compact else 140
    intro = ((width - intro_w) // 2, max(play_top, (height - intro_h) // 2), intro_w, intro_h)
    footer_h = 54 if compact else 68
    menu_footer = (margin, height - margin - footer_h, width - margin * 2, footer_h)
    card_top = max(header[1] + header[3] + 56, round(height * 0.30))
    card_bottom = menu_footer[1] - gap
    if width < 640:
        # Only a very narrow window stacks Challenge above Zen.
        card_h = max(72, (card_bottom - card_top - gap) // 2)
        menu_cards = (
            (margin * 2, card_top, width - margin * 4, card_h),
            (margin * 2, card_top + card_h + gap, width - margin * 4, card_h),
        )
    else:
        # Challenge left, Zen right at every usual window size.  Cards grow
        # with the window like the text does: wide enough for the scaled
        # title, tall enough for the title and three lines of detail.
        grow = max(1.0, scale)
        font_small, font_big = max(14, round(20 * scale)), max(25, round(44 * scale))
        card_pad = round((16 if compact else 24) * grow)
        text_h = round(1.3 * font_big) + 3 * round(1.35 * font_small)
        card_w = min(round(460 * grow), (width - margin * 5) // 2)
        card_h = max(72, min(max(round(165 * grow), text_h + 2 * card_pad), card_bottom - card_top))
        side = (width - card_w * 2) // 3
        menu_cards = ((side, card_top, card_w, card_h), (side * 2 + card_w, card_top, card_w, card_h))
    return ResponsiveLayout(
        width, height, safe, header, play_safe, coach, breath_status,
        diagnostics, intro, menu_cards, menu_footer, compact,
        max(14, round(20 * scale)), max(17, round(24 * scale)),
        max(25, round(44 * scale)), max(34, round(58 * scale)),
    )


def fit_text(text: str, measure, max_width: int, max_lines: int = 2) -> list[str]:
    """Word-wrap measured text and elide only after the line budget is spent."""

    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words.pop(0)
    while words:
        candidate = f"{current} {words[0]}"
        if measure(candidate) <= max_width:
            current = candidate
            words.pop(0)
        else:
            lines.append(current)
            current = words.pop(0)
            if len(lines) == max_lines - 1:
                break
    if words:
        remainder = " ".join([current, *words])
        if measure(remainder) <= max_width:
            current = remainder  # the rest fits on the last line: no ellipsis
        else:
            while remainder and measure(remainder + "...") > max_width:
                remainder = remainder[:-1].rstrip()
            current = remainder + ("..." if remainder else "")
    lines.append(current)
    return lines[:max_lines]
