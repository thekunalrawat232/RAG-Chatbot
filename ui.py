"""
ui.py
-----
Presentation helpers for the Streamlit front-end.

Everything here is display-only: static markup, and small functions that turn
data into HTML. Any text that comes from a user or a PDF is escaped.
"""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "assets"


@st.cache_data
def _svg_uri(name: str) -> str:
    """Return an SVG asset as a data URI (st.html strips inline <svg>)."""
    return "data:image/svg+xml;base64," + b64encode((ASSETS / name).read_bytes()).decode()


def load_styles() -> None:
    """Inject the app stylesheet."""
    st.html(f"<style>{(ASSETS / 'styles.css').read_text(encoding='utf-8')}</style>")


def plural(count: int, noun: str) -> str:
    """Return e.g. "1 page" or "12 pages"."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def brand() -> None:
    st.html(f'<div class="brand"><img src="{_svg_uri("logo.svg")}" alt="">PDF Chat</div>')


def hero_copy() -> None:
    st.html("""
    <div class="hero-copy">
      <h1>Ask your PDFs. See the page each answer came from.</h1>
      <p>Upload contracts, papers or reports and ask in plain language.
         Every answer comes with the passages behind it, so you can check it yourself.</p>
    </div>
    """)


def hero_note() -> None:
    st.html("""
    <p class="fine-print">Only the passages that match your question are sent to
       Google Gemini. Scanned PDFs need text recognition (OCR) first.</p>
    """)


def hero_art() -> None:
    st.html(
        f'<img class="hero-art" src="{_svg_uri("hero.svg")}" '
        'alt="A contract page with one sentence highlighted, and an answer citing that page">'
    )


def sidebar_label(text: str, detail: str = "") -> None:
    st.html(f'<div class="side-label">{escape(text)}<span>{escape(detail)}</span></div>')


def document_row(name: str, pages: int, passages: int) -> None:
    safe = escape(name)
    st.html(
        f'<div class="doc"><b title="{safe}">{safe}</b>'
        f"<small>{plural(pages, 'page')}, {plural(passages, 'passage')}</small></div>"
    )


def ready_heading(names: list[str]) -> None:
    subject = names[0] if len(names) == 1 else plural(len(names), "document")
    st.html(f"""
    <div class="ready">
      <h1>What would you like to know?</h1>
      <p>Ready to answer from {escape(subject)}. Ask your own question or start with one of these.</p>
    </div>
    """)


def source_list(sources: list[dict]) -> None:
    """Show the retrieved passages behind an answer, collapsed by default."""
    pages = {(s["name"], s["page"]) for s in sources}
    label = f"{plural(len(sources), 'passage')} from {plural(len(pages), 'page')}"
    with st.expander(label, icon=":material/menu_book:"):
        st.html("".join(
            f'<div class="passage"><header><mark>Page {escape(str(s["page"]))}</mark>'
            f'{escape(s["name"])}</header><p>{escape(s["text"])}</p></div>'
            for s in sources
        ))
