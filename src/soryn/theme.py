"""Named colour tokens. One built-in dark theme; CSS is formatted from these."""

from __future__ import annotations

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0d1117",
        "fg": "#e6edf3",
        "ok": "#3fb950",
        "warn": "#d29922",
        "critical": "#f85149",
        "muted": "#8b949e",
        "accent": "#79c0ff",
        "panel": "#161b22",
        "border": "#30363d",
    }
}


def theme_tokens(name: str) -> dict[str, str]:
    return dict(THEMES.get(name, THEMES["dark"]))


def render_css(name: str = "dark") -> str:
    t = theme_tokens(name)
    return f"""
Screen {{
    background: {t["bg"]};
    color: {t["fg"]};
}}

#gpu-grid {{
    height: 1fr;
    padding: 0 1;
}}

#gpu-cards {{
    height: auto;
}}

#bottom {{
    height: 14;
    padding: 0 1 1 1;
}}

#compare {{
    height: auto;
}}

#processes {{
    width: 3fr;
    margin-right: 1;
}}

#insights {{
    width: 2fr;
}}

.sys-card {{
    width: 1fr;
    height: 5;
    border: tall {t["border"]};
    padding: 0 1;
    margin: 0 1 0 0;
}}

#app-strip {{
    height: auto;
    padding: 0 1;
}}

#no-gpu {{
    color: {t["muted"]};
    padding: 1 2;
}}

#detail-title, #proc-title, #help-title {{
    padding: 1 2 0 2;
    color: {t["accent"]};
}}

#detail-card, #detail-fields {{
    padding: 0 1;
    height: auto;
}}

#detail-sparks {{
    padding: 0 2;
    height: auto;
}}

#detail-procs, #proc-table {{
    height: 1fr;
    padding: 0 1 1 1;
}}

#help-body {{
    background: {t["bg"]};
    border: tall {t["border"]};
    margin: 2 6;
    padding: 1 2;
}}

Footer {{
    background: {t["panel"]};
}}
"""
