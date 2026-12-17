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


def test_min_period_counts_half_cycle_paths_double():
    from rtlflow.vivado import min_period

    pulse = "Min Period        n/a     FDCE/C   n/a            0.550         4.000       3.450      SLICE_X65Y241  clk1_en_reg/C\n"
    assert min_period("2.000 1.730\n4.000 3.396\n", pulse, 4.0) == 0.604  # not 4 - 1.73
    assert min_period("2.000 1.000\n4.000 3.396\n", pulse, 4.0) == 2.0
    assert min_period("4.000 3.900\n", pulse, 4.0) == 0.55  # the flip-flop is the limit
    assert min_period("4.000 -1.000\n", "", 4.0) == 5.0
    assert min_period("", pulse, 4.0) is None


def test_power_is_read_below_a_milliwatt():
    from rtlflow.vivado import figure_of_merit, parse_power

    p = parse_power('<POWERDATA activityLevel="vectorless"><SOURCE name="Vccint" voltage="0.850000" icc="0.000074" '
                    'iccq="0.135315" power="0.115080">')
    assert p == {"dynamic_uw": 62.9, "static_w": 0.115, "activity": "vectorless"}
    m = {"fmax_mhz": 1000.0, "power": {"dynamic_uw": 50.0}, "util": {"lut": 3.0, "ff": 2.0, "dsp": 0.0}}
    assert figure_of_merit(m) == 4000.0
    assert figure_of_merit({**m, "util": {"lut": 3.0, "dsp": 1.0}}) is None
    assert parse_power("") == {}


def test_vivado_tiles_show_power_and_fom_when_measured():
    import io

    from rich.console import Console

    from rtlflow.tui import look

    v = {"fmax_mhz": 1655.6, "timing": {"wns": 1.73}, "clock_ns": 4.0, "met": True, "util": {"lut": 3.0, "ff": 2.0}}
    for extra, shown in (({}, False), ({"power": {"dynamic_uw": 62.9}, "fom": 5264.0}, True)):
        console = Console(width=118, file=io.StringIO())
        console.print(look.vivado_tiles({**v, **extra}))
        assert ("dynamic power" in console.file.getvalue()) is shown
        assert ("FOM" in console.file.getvalue()) is shown
        if shown:
            print(console.file.getvalue())
