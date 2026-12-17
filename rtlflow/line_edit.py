"""Line edits: a lint-fix round asks the generator to change numbered lines, not to rewrite the file.

The generator sees each target file as a numbered listing (`numbered`) and answers with blocks

    <replace lines="A-B">        lines A..B (1-based, inclusive; "A" = one line) become the body;
    ...                          an empty body deletes them
    </replace>
    <insert after="N">           the body goes after line N (0 = before line 1)
    ...
    </insert>

plus file="<path>" on every block when there are several target files. Line numbers always
refer to the listing the model was shown: edits are checked against it (in range, replaced
ranges disjoint, no insert inside a replaced range) and applied in one pass, so their order
does not matter. Any bad block rejects the whole answer (EditError); text outside the blocks
is ignored.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

BLOCK_RE = re.compile(r"<(?P<kind>replace|insert)\b(?P<attrs>[^>]*)>(?P<body>.*?)</(?P=kind)\s*>",
                      re.DOTALL | re.IGNORECASE)
ATTR_RE = re.compile(r"""(\w+)\s*=\s*["']([^"']*)["']""")
RANGE_RE = re.compile(r"(\d+)\s*(?:[-–:]\s*(\d+))?")
PREFIX_RE = re.compile(r"^\s*\d+\| ?")  # a listing prefix the model copied into a body


class EditError(ValueError):
    pass


@dataclass
class Edit:
    file: str
    kind: str          # replace | insert
    start: int         # replace: first line; insert: the line the body goes after
    end: int           # replace: last line; insert: == start
    lines: list[str]

    def label(self) -> str:
        if self.kind == "insert":
            return f"+{len(self.lines)} after {self.start}"
        span = f"{self.start}" if self.start == self.end else f"{self.start}-{self.end}"
        return f"{span} -> {len(self.lines)} line(s)"


def numbered(text: str) -> str:
    lines = text.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}}| {line}".rstrip() for i, line in enumerate(lines, 1))


def _body(raw: str) -> list[str]:
    lines = raw.split("\n")
    if lines and not lines[0].strip():   # the newline after the opening tag
        lines = lines[1:]
    if lines and not lines[-1].strip():  # the newline (and indentation) before the closing tag
        lines = lines[:-1]
    if lines and all(PREFIX_RE.match(x) for x in lines if x.strip()):
        lines = [PREFIX_RE.sub("", x, count=1) for x in lines]
    return lines


def parse(text: str, files: list[str]) -> list[Edit]:
    blocks = list(BLOCK_RE.finditer(text))
    if not blocks:
        raise EditError("no <replace>/<insert> blocks in the answer")
    edits: list[Edit] = []
    for b in blocks:
        attrs = {k.lower(): v.strip() for k, v in ATTR_RE.findall(b["attrs"])}
        file = attrs.get("file") or (files[0] if len(files) == 1 else "")
        if file not in files:
            raise EditError(f"block names file {file!r}; expected one of {', '.join(files)}")
        kind = b["kind"].lower()
        key = "lines" if kind == "replace" else "after"
        m = RANGE_RE.fullmatch(attrs.get(key, ""))
        if not m or (kind == "insert" and m[2]):
            want = 'lines="A-B"' if kind == "replace" else 'after="N"'
            raise EditError(f"<{kind}> needs {want}, got {b['attrs'].strip()!r}")
        start = int(m[1])
        edits.append(Edit(file, kind, start, int(m[2] or start), _body(b["body"])))
    return edits


def apply(sources: dict[str, str], edits: list[Edit]) -> dict[str, str]:
    """`sources` with `edits` applied; raises EditError if any edit does not fit its file."""
    out = dict(sources)
    for name in dict.fromkeys(e.file for e in edits):
        text = sources[name]
        lines = text.splitlines()
        n = len(lines)
        replaces: dict[int, Edit] = {}
        inserts: dict[int, list[str]] = {}
        for e in edits:
            if e.file != name:
                continue
            if e.kind == "replace":
                if not 1 <= e.start <= e.end <= n:
                    raise EditError(f"{name}: lines {e.start}-{e.end} outside 1-{n}")
                replaces[e.start] = e
            else:
                if not 0 <= e.start <= n:
                    raise EditError(f"{name}: insert after {e.start} outside 0-{n}")
                inserts.setdefault(e.start, []).extend(e.lines)
        spans = sorted((e.start, e.end) for e in edits if e.file == name and e.kind == "replace")
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            if b0 <= a1:
                raise EditError(f"{name}: replaced lines {a0}-{a1} and {b0}-{b1} overlap")
        for after in inserts:
            if any(a0 <= after < a1 for a0, a1 in spans):
                raise EditError(f"{name}: insert after {after} falls inside a replaced range")
        result = list(inserts.get(0, []))
        i = 1
        while i <= n:
            if e := replaces.get(i):
                result += e.lines
                i = e.end
            else:
                result.append(lines[i - 1])
            result += inserts.get(i, [])
            i += 1
        out[name] = "\n".join(result) + ("\n" if result else "")
    return out


def as_json(edits: list[Edit]) -> list[dict[str, Any]]:
    return [asdict(e) for e in edits]


def summary(edits: list[Edit]) -> str:
    return "; ".join(f"{e.file} {e.label()}" for e in edits)
