#!/usr/bin/env python3
"""Rewrite every entry of Doxygen's citation list in the IEEE style of the other surfaces.

Doxygen renders the list with its own BibTeX style (full first names, the year last, no DOI) and numbers it
alphabetically. Each entry is replaced by the line of tools/references/render_references.py, the renderer of
the R help pages, the docstrings and the header comments: the venue in italics, the title in quotes, the DOI
as a link. The entries are then numbered in the order of their first citation, as IEEE numbers them: the
landing page first, then the guide pages in the order of pages_nav.js, then any other page. The labels of the
citation links on every page follow.

    python3 ieee_citelist.py <citelist.html> <references.bib>
"""
import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "references"))
import render_references as rr  # noqa: E402


def entry_html(entry):
    out = []
    for kind, text, url in rr.segments(entry):
        text = html.escape(text, quote=False)
        if kind == "em":
            out.append(f"<em>{text}</em>")
        elif kind == "link":
            out.append(f'<a href="{html.escape(url)}">{text}</a>')
        else:
            out.append(text)
    return "".join(out)


def main(html_path, bib_path):
    page = Path(html_path).read_text(encoding="utf-8")
    entries = rr.parse_bib(Path(bib_path).read_text(encoding="utf-8"))
    done, unknown = 0, []

    def repl(m):
        nonlocal done
        key = m.group(1)
        if key not in entries:
            unknown.append(key)
            return m.group(0)
        done += 1
        return f'{m.group(0)[:m.start(2) - m.start(0)]}<dd><p class="startdd">{entry_html(entries[key])}</p>\n</dd>'

    # every entry: the anchor with its key in the <dt>, then the <dd> up to its end
    new = re.sub(r'id="CITEREF_([^"]+)".*?</dt>\s*(<dd>.*?</dd>)', repl, page, flags=re.S)
    Path(html_path).write_text(new, encoding="utf-8")
    renumbered = renumber(Path(html_path))
    print(f"citation list: {done} entries in the IEEE style, numbered in citation order over {renumbered} pages"
          + (f", unknown keys: {unknown}" if unknown else ""))
    return 1 if unknown else 0


_LINK = re.compile(r'(<a class="el" href="citelist\.html#CITEREF_([^"]+)">)\[\d+\](</a>)')
_PAIR = re.compile(r'<dt><a class="anchor" id="CITEREF_([^"]+)"></a>\[\d+\]</dt>\s*<dd>.*?</dd>', re.S)


def page_order(html_dir):
    """The landing page, the guide pages in the order of pages_nav.js, then the other pages by name."""
    nav = (html_dir / "pages_nav.js").read_text(encoding="utf-8")
    guide = re.findall(r'\["([a-z_]+\.html)",', nav)
    first = ["index.html"] + guide
    rest = sorted(f.name for f in html_dir.glob("*.html") if f.name not in first and f.name != "citelist.html")
    return [html_dir / name for name in first + rest if (html_dir / name).exists()]


def renumber(citelist):
    """Number the entries in the order of their first citation and relabel every citation link."""
    html_dir = citelist.parent
    order = {}
    pages = []
    for page in page_order(html_dir):
        text = page.read_text(encoding="utf-8")
        keys = [m.group(2) for m in _LINK.finditer(text)]
        if keys:
            pages.append(page)
        for key in keys:
            order.setdefault(key, len(order) + 1)
    listing = citelist.read_text(encoding="utf-8")
    pairs = {m.group(1): m.group(0) for m in _PAIR.finditer(listing)}
    for key in pairs:                                   # listed but cited nowhere: after the cited ones
        order.setdefault(key, len(order) + 1)
    ranked = sorted(pairs, key=order.get)
    body = "\n".join(re.sub(r"</a>\[\d+\]</dt>", f"</a>[{order[k]}]</dt>", pairs[k], count=1) for k in ranked)
    start = min(m.start() for m in _PAIR.finditer(listing))
    end = max(m.end() for m in _PAIR.finditer(listing))
    citelist.write_text(listing[:start] + body + listing[end:], encoding="utf-8")
    for page in pages:
        text = page.read_text(encoding="utf-8")
        page.write_text(_LINK.sub(lambda m: f"{m.group(1)}[{order[m.group(2)]}]{m.group(3)}", text),
                        encoding="utf-8")
    return len(pages)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
