from __future__ import annotations

import math
from html import escape
from typing import Any


def _compact(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def usage_chart_svg(history: list[dict[str, Any]]) -> str:
    """Render a seven-day input/output token chart as a self-contained SVG."""
    width, height = 760, 330
    plot_x, plot_y, plot_width, plot_height = 78, 70, 650, 190
    plot_bottom = plot_y + plot_height
    points = [
        {
            "date": escape(str(day["date"])[5:]),
            "input": max(0, int(day.get("inputTokens", 0))),
            "output": max(0, int(day.get("outputTokens", 0))),
            "used": max(0, int(day.get("usedTokens", 0))),
        }
        for day in history
    ]
    max_used = max((point["used"] for point in points), default=0)
    step = max(1, math.ceil(max_used / 4))
    axis_max = step * 4
    slot_width = plot_width / max(len(points), 1)
    bar_width = min(42, slot_width * 0.52)

    fragments = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="usage-title usage-description">',
        '<title id="usage-title">Gemini token usage, last seven days</title>',
        '<desc id="usage-description">Daily token totals split into input and output.</desc>',
        '<defs><linearGradient id="input-bar" x1="0" x2="0" y1="0" y2="1">'
        '<stop offset="0" stop-color="#55e5ff"/><stop offset="1" stop-color="#0784c4"/>'
        '</linearGradient><linearGradient id="output-bar" x1="0" x2="0" y1="0" y2="1">'
        '<stop offset="0" stop-color="#91a9ff"/><stop offset="1" stop-color="#415de8"/>'
        '</linearGradient></defs>',
        '<rect width="100%" height="100%" rx="16" fill="#071321"/>',
        '<text x="24" y="32" fill="#eefaff" font-size="16" font-weight="700">'
        'Tokens used <tspan fill="#91a9c2" font-size="12" font-weight="400">'
        '· last 7 days</tspan></text>',
        '<rect x="510" y="20" width="10" height="10" rx="3" fill="url(#input-bar)"/>',
        '<text x="526" y="29" fill="#b9d8e8" font-size="11">Input</text>',
        '<rect x="588" y="20" width="10" height="10" rx="3" fill="url(#output-bar)"/>',
        '<text x="604" y="29" fill="#b9d8e8" font-size="11">Output</text>',
    ]

    for tick in range(5):
        y = plot_bottom - (plot_height * tick / 4)
        value = step * tick
        fragments.append(
            f'<line x1="{plot_x}" y1="{y:.1f}" x2="{plot_x + plot_width}" '
            f'y2="{y:.1f}" stroke="#244054" stroke-width="1" opacity="0.72"/>'
        )
        fragments.append(
            f'<text x="{plot_x - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#91a9c2" font-size="10">{_compact(value)}</text>'
        )

    for index, point in enumerate(points):
        center = plot_x + slot_width * (index + 0.5)
        x = center - bar_width / 2
        used = point["used"]
        components = point["input"] + point["output"]
        input_tokens = round(used * point["input"] / components) if components else 0
        output_tokens = used - input_tokens
        input_height = plot_height * input_tokens / axis_max
        output_height = plot_height * output_tokens / axis_max
        input_y = plot_bottom - input_height
        output_y = input_y - output_height

        if input_height:
            fragments.append(
                f'<rect x="{x:.1f}" y="{input_y:.1f}" width="{bar_width:.1f}" '
                f'height="{input_height:.1f}" rx="4" fill="url(#input-bar)"/>'
            )
        if output_height:
            fragments.append(
                f'<rect x="{x:.1f}" y="{output_y:.1f}" width="{bar_width:.1f}" '
                f'height="{output_height:.1f}" rx="4" fill="url(#output-bar)"/>'
            )
        if used:
            fragments.append(
                f'<text x="{center:.1f}" y="{max(plot_y - 4, output_y - 7):.1f}" '
                f'text-anchor="middle" fill="#eaf8ff" font-size="10">'
                f'{_compact(used)}</text>'
            )
        fragments.append(
            f'<text x="{center:.1f}" y="{plot_bottom + 20}" text-anchor="middle" '
            f'fill="#9db7c9" font-size="10">{point["date"]}</text>'
        )

    if max_used == 0:
        fragments.append(
            f'<text x="{plot_x + plot_width / 2}" y="{plot_y + plot_height / 2}" '
            'text-anchor="middle" fill="#8da8bb" font-size="13">'
            'No Gemini usage recorded yet</text>'
        )

    fragments.append("</svg>")
    return "".join(fragments)
