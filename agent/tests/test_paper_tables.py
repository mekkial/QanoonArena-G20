from agent.monitor.paper_tables import ablation_rows, cost_rows, error_rows
from agent.tests.test_monitor import write_run


def runs(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 1, 1000)
    write_run(tmp_path, "M3+A1", 13, 1, 1000)
    exp = tmp_path / "G20EXP_M3+A1_dev_s13.csv"
    (tmp_path / "G20_M3+A1_dev_s13.csv").rename(tmp_path / "keep.csv")
    write_run(tmp_path, "M3+A1", 13, 0, 2000)
    (tmp_path / "G20_M3+A1_dev_s13.csv").rename(exp)
    (tmp_path / "keep.csv").rename(tmp_path / "G20_M3+A1_dev_s13.csv")


def test_ablation_uses_the_g20_baseline_for_the_experiment_group(tmp_path):
    runs(tmp_path)
    rows = ablation_rows(tmp_path, exp_label="budget 256")
    assert rows[0].startswith("budget 256 & ") and rows[1].startswith("budget 768 (default) & ")
    assert "2000" in rows[0] and "1000" in rows[1]
    assert rows[0].split(" & ")[1].startswith("27.50")   # 0.15*0 cite? -> computed below, efficiency 0.5


def test_cost_rows_add_training_gpu_hours_only_to_trained_versions(tmp_path):
    runs(tmp_path)
    rows = cost_rows(tmp_path, gpu_hours=5.25)
    assert rows[0].startswith("M0+A0 & 100 & 100 & 0")
    assert any(r.startswith("M3+A1") and r.rstrip(" \\\\").endswith("5.25") for r in rows)


def test_error_rows_count_codes_per_version(tmp_path):
    f = tmp_path / "ERRORS.csv"
    f.write_text("config,seed,session_id,turn,code,secondary_code,note\n"
                 "M0+A0,13,S1,1,E3,,x\nM0+A0,13,S2,1,E3,,x\nM3+A1,42,S3,1,E1,,x\n")
    rows = error_rows(f)
    assert rows[0] == "M0+A0 & 0 & 0 & 2 & 0 & 0 & 0 & 0 & 0 \\\\"
    assert rows[-1] == "M3+A1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\\\"


def test_ablation_lists_every_experiment_group_then_the_default(tmp_path):
    runs(tmp_path)
    (tmp_path / "G20EXP2_M3+A1_dev_s13.csv").write_bytes((tmp_path / "G20_M3+A1_dev_s13.csv").read_bytes())
    rows = ablation_rows(tmp_path, exps=(("G20EXP", "budget 256"), ("G20EXP2", "word table off")))
    assert [r.split(" & ")[0] for r in rows] == ["budget 256", "word table off", "budget 768 (default)"]
    assert rows[1].split(" & ")[1:3] == rows[2].split(" & ")[1:3]      # same data -> same score and recall


def test_missing_experiment_group_becomes_a_comment(tmp_path):
    runs(tmp_path)
    rows = ablation_rows(tmp_path, exps=(("G20EXP2", "word table off"),))
    assert rows[0].startswith("% word table off: no G20EXP2")
