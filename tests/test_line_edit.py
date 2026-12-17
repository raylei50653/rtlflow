"""Line edits for lint-fix rounds: parsing and applying (the fix loop itself: test_lint.py)."""

import pytest

from rtlflow import line_edit as le

SRC = "a\nb\nc\nd\ne\n"
F = ["rtl/m.sv"]


def edit(answer: str, src: str = SRC, files: list[str] = F) -> str:
    return le.apply({f: src for f in files}, le.parse(answer, files))[files[0]]


def test_numbered_pads_and_strips():
    assert le.numbered("x\n\n" + "y\n" * 9) == " 1| x\n 2|\n" + "\n".join(f"{i:>2}| y" for i in range(3, 12))


@pytest.mark.parametrize("answer,want", [
    ('<replace lines="2-3">\nB\nC\nC2\n</replace>', "a\nB\nC\nC2\nd\ne\n"),
    ('<replace lines="4">\nD\n</replace>', "a\nb\nc\nD\ne\n"),
    ('<replace lines="2-4">\n</replace>', "a\ne\n"),                       # empty body deletes
    ('<insert after="0">\ntop\n</insert>', "top\na\nb\nc\nd\ne\n"),
    ('<insert after="5">\nend\n</insert>', "a\nb\nc\nd\ne\nend\n"),
    # order does not matter: numbers refer to the listing; an insert after a replaced range follows it
    ('<insert after="3">\nX\n</insert>\n<replace lines="1">\nA\n</replace><replace lines="2-3">\nBC\n</replace>',
     "A\nBC\nX\nd\ne\n"),
    ('ok, here:\n```xml\n<replace lines="5">\n  5| e2\n</replace>\n```', "a\nb\nc\nd\ne2\n"),  # copied prefix
    ("<REPLACE lines='1 - 2'>\n    x\n    </REPLACE>", "    x\nc\nd\ne\n"),
])
def test_apply(answer, want):
    assert edit(answer) == want


@pytest.mark.parametrize("answer,error", [
    ("module m; endmodule", "no <replace>"),
    ('<replace lines="5-6">\nx\n</replace>', "outside 1-5"),
    ('<replace lines="0">\nx\n</replace>', "outside 1-5"),
    ('<insert after="6">\nx\n</insert>', "outside 0-5"),
    ('<replace lines="1-3">\nx\n</replace><replace lines="3">\ny\n</replace>', "overlap"),
    ('<replace lines="2-4">\nx\n</replace><insert after="3">\ny\n</insert>', "inside a replaced range"),
    ('<replace lines="all">\nx\n</replace>', 'needs lines="A-B"'),
    ('<insert after="1-2">\nx\n</insert>', 'needs after="N"'),
    ('<replace lines="1" file="rtl/other.sv">\nx\n</replace>', "rtl/other.sv"),
])
def test_rejects(answer, error):
    with pytest.raises(le.EditError, match=error):
        edit(answer)


def test_multi_file_needs_file_attribute():
    files = ["rtl/a.sv", "rtl/b.sv"]
    with pytest.raises(le.EditError, match="expected one of"):
        le.parse('<replace lines="1">\nx\n</replace>', files)
    out = le.apply({"rtl/a.sv": SRC, "rtl/b.sv": SRC},
                   le.parse('<replace file="rtl/b.sv" lines="1">\nx\n</replace>', files))
    assert out == {"rtl/a.sv": SRC, "rtl/b.sv": "x\nb\nc\nd\ne\n"}
