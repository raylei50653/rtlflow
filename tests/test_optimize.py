"""FOM optimisation: what is accepted, and what is recognised as cheating (no model, no Vivado)."""

import shutil
from pathlib import Path

import pytest

from rtlflow import optimize, vivado

DIVIDER = """\
module div #(parameter WIDTH = 6) (
    input  logic clk, input logic rst, input logic start,
    input  logic [WIDTH-1:0] dividend, input logic [WIDTH-1:0] divisor,
    output logic [WIDTH-1:0] quotient, output logic [WIDTH-1:0] remainder, output logic valid);
  logic [WIDTH-1:0] d; logic [WIDTH-1:0] q; logic [WIDTH:0] r; logic [7:0] n; logic run;
  wire [WIDTH:0] shifted = {r[WIDTH-1:0], q[WIDTH-1]};
  wire fits = shifted >= {1'b0, d};
  assign quotient = q; assign remainder = r[WIDTH-1:0];
  always_ff @(posedge clk or negedge rst)
    if (!rst) begin d <= 0; q <= 0; r <= 0; n <= 0; run <= 0; valid <= 0; end
    else begin
      valid <= 0;
      if (start) begin d <= divisor; q <= dividend; r <= 0; n <= 0; run <= 1; end
      else if (run) begin
        r <= fits ? shifted - {1'b0, d} : shifted; q <= {q[WIDTH-2:0], fits}; n <= n + 1;
        if (n == WIDTH - 1) begin run <= 0; valid <= 1; end
      end
    end
endmodule
"""
needs_iverilog = pytest.mark.skipif(not shutil.which("iverilog"), reason="iverilog not installed")


def ports(tmp_path: Path) -> list[dict]:
    f = tmp_path / "div.sv"
    f.write_text(DIVIDER)
    return vivado.analyze(vivado.Design("div", [f]))["ports"]


def compare(tmp_path: Path, new: str) -> str:
    return optimize.compare({"div.sv": DIVIDER}, {"div.sv": new}, "div", ports(tmp_path), tmp_path / "cmp", cycles=5000)


@needs_iverilog
def test_compare_accepts_an_honest_rewrite(tmp_path):
    # r never needs its extra bit between steps; the intermediate values of the outputs may differ
    new = DIVIDER.replace("assign quotient = q;", "assign quotient = valid ? q : '0;").replace("logic [7:0] n", "logic [3:0] n")
    assert new != DIVIDER
    assert compare(tmp_path, new) == ""


@needs_iverilog
@pytest.mark.parametrize("a, b, why", [
    ("d <= divisor;", "d <= divisor & 6'd7;", "MISMATCH"),                # right for the small divisors a testbench tries
    ("q <= 0; r <= 0; n <= 0; run <= 0; valid <= 0; end", "q <= 1; r <= 0; n <= 0; run <= 0; valid <= 0; end", "in reset"),
    ("n == WIDTH - 1", "n == WIDTH - 2", "MISMATCH"),                     # one cycle early
    (">= {1'b0, d}", ">= {1'b0, divisor}", "operands changed 1 cycle(s) after start"),  # relies on the caller holding the operands
])
def test_compare_catches_cheating(tmp_path, a, b, why):
    assert a in DIVIDER
    assert why in compare(tmp_path, DIVIDER.replace(a, b))


@needs_iverilog
def test_compare_finds_when_the_original_stops_looking_at_its_operands(tmp_path):
    late = (DIVIDER.replace("logic run;", "logic run, load;").replace("run <= 0; valid <= 0; end", "run <= 0; load <= 0; valid <= 0; end")
            .replace("if (start) begin d <= divisor;", "load <= start;\n      if (load) begin d <= divisor;"))
    lazy = late.replace(">= {1'b0, d}", ">= {1'b0, divisor}").replace("- {1'b0, d}", "- {1'b0, divisor}")
    assert late != DIVIDER and lazy != late
    files = lambda t: {"div.sv": t}  # noqa: E731
    run = lambda new: optimize.compare(files(late), files(new), "div", ports(tmp_path), tmp_path / "cmp", cycles=5000)  # noqa: E731
    assert run(late) == ""
    assert "operands changed 2 cycle(s) after start" in run(lazy)


def test_interface_must_not_change():
    same = optimize.interface({"a": DIVIDER}, "div")
    assert same == optimize.interface({"a": DIVIDER.replace("logic run", "logic busy").replace("run", "busy")}, "div")
    assert same != optimize.interface({"a": DIVIDER.replace("WIDTH = 6", "WIDTH = 5")}, "div")
    assert optimize.interface({"a": DIVIDER}, "other") == "no module other"


def test_parse_files():
    assert optimize.parse_files("```systemverilog\nmodule a;\nendmodule\n```\nDone.", ["rtl/a.sv"]) == {
        "rtl/a.sv": "module a;\nendmodule\n"}
    two = "// FILE: rtl/a.sv\nmodule a;\nendmodule\n// FILE: rtl/b.sv\nmodule b;\nendmodule\n"
    assert list(optimize.parse_files(two, ["rtl/a.sv", "rtl/b.sv"])) == ["rtl/a.sv", "rtl/b.sv"]
    with pytest.raises(ValueError):
        optimize.parse_files("I cannot improve this.", ["rtl/a.sv"])


@needs_iverilog
def test_a_simulation_that_never_ends_is_stopped_with_its_children(tmp_path):
    import subprocess
    import time

    harness = tmp_path / "harness"
    (harness / "src").mkdir(parents=True)
    (harness / "rtl").mkdir()
    (harness / "rtl/a.sv").write_text("module a; endmodule\n")
    (harness / "docker-compose.yml").write_text("services:\n  t:\n    command: sh -c 'sleep 4321 | cat'\n")
    t = time.monotonic()
    assert "no result after 1 s" in optimize.simulate(harness, {"rtl/a.sv": "module a; endmodule\n"}, tmp_path, 2, limit=1)
    assert time.monotonic() - t < 10
    assert not subprocess.run(["pgrep", "-f", "sleep 4321"], capture_output=True, text=True).stdout
