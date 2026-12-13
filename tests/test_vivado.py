"""Vivado stage: XDC generation and report parsing (no Vivado needed)."""

from rtlflow.vivado import Settings, make_xdc, parse_route_status, parse_timing_summary, parse_util

PORTS = [{"name": "clk", "dir": "in", "width": 1}, {"name": "rst", "dir": "in", "width": 1},
         {"name": "a", "dir": "in", "width": 32}, {"name": "y", "dir": "out", "width": 8}]


def test_xdc_sequential_spells_out_ports():
    xdc = make_xdc(["clk"], Settings(clock_ns=4.0), PORTS)
    assert "create_clock -name clk0 -period 4.000 [get_ports {clk}]" in xdc
    assert "-max 0.5 [get_ports {rst a[*]}]" in xdc
    assert "[get_ports {y[*]}]" in xdc
    assert "remove_from_collection" not in xdc and "$" not in xdc  # XDC has no variables


def test_xdc_combinational_uses_virtual_clock():
    xdc = make_xdc([], Settings(clock_ns=5.0), PORTS[2:])
    assert "create_clock -name vclk -period 5.000\n" in xdc
    assert "get_ports {clk}" not in xdc


def test_xdc_two_clocks_are_async():
    xdc = make_xdc(["wr_clk", "rd_clk"], Settings(), [{"name": "wr_clk", "dir": "in", "width": 1},
                                                    {"name": "rd_clk", "dir": "in", "width": 1}])
    assert "set_clock_groups -asynchronous -group clk0 -group clk1" in xdc


def test_parse_reports():
    util = """
| CLB LUTs*               |   66 |     0 |          0 |    230400 |  0.03 |
| CLB Registers           |   66 |     0 |          0 |    460800 |  0.01 |
| DSPs                    |    0 |     0 |          0 |      1728 |  0.00 |
"""
    assert parse_util(util) == {"lut": 66.0, "ff": 66.0, "dsp": 0.0}
    timing = """
    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints     WPWS(ns)     TPWS(ns)  TPWS Failing Endpoints  TPWS Total Endpoints
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------     --------     --------  ----------------------  --------------------
      2.784        0.000                      0                  132        0.050        0.000                      0                  132        1.725        0.000                       0                    67
"""
    t = parse_timing_summary(timing)
    assert t["wns"] == 2.784 and t["whs"] == 0.05 and t["setup_fail"] == 0
    assert parse_route_status("# of nets with routing errors.......... :           0 :") == "ok"
