import importlib

from rtlflow import config


def test_local_settings_are_merged_over_the_defaults(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(
        '[llm]\nbase_url = "http://127.0.0.1:9931/v1"\nlaunch_script = "scripts/llama-server.sh"\n'
        "[llm.roles.generator]\ntemperature = 0.7\ntop_p = 0.8\n"
        '[vivado]\nroot = "/mnt/c/AMDDesignTools/2025.2/Vivado"\nclock_ns = 4.0\n')
    (tmp_path / "config.local.toml").write_text(
        '[llm.roles.generator]\ntemperature = 0.5\n[vivado]\nroot = "/mnt/c/Xilinx/Vivado/2024.2"\n')
    monkeypatch.setenv("RTLFLOW_CONFIG", str(tmp_path / "config.toml"))
    cfg = importlib.reload(config)
    try:
        assert cfg.get("vivado", "root") == "/mnt/c/Xilinx/Vivado/2024.2"
        assert cfg.get("vivado", "clock_ns") == 4.0  # kept from the defaults
        assert cfg.get("llm", "roles")["generator"] == {"temperature": 0.5, "top_p": 0.8}
        assert cfg.get("llm", "base_url") == "http://127.0.0.1:9931/v1"
        assert cfg.path("llm", "launch_script") == cfg.ROOT / "scripts" / "llama-server.sh"  # relative to the repo
        assert cfg.path("vivado", "root").is_absolute()
    finally:
        monkeypatch.delenv("RTLFLOW_CONFIG")
        importlib.reload(config)


def test_without_a_local_file_the_defaults_stand(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[vivado]\npart = "xczu7eg-ffvc1156-2-e"\n')
    monkeypatch.setenv("RTLFLOW_CONFIG", str(tmp_path / "config.toml"))
    cfg = importlib.reload(config)
    try:
        assert cfg.get("vivado", "part") == "xczu7eg-ffvc1156-2-e"
    finally:
        monkeypatch.delenv("RTLFLOW_CONFIG")
        importlib.reload(config)
