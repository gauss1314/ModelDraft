"""冒烟测试：用几百个合成用户、极少的训练步数把全流程跑一遍，只检查能跑通、产物齐全。

运行：pytest -q tests/test_smoke.py（CPU 上约半分钟）
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "synthetic_cpu.yaml"


def _run(script, tmp, *extra):
    sets = [
        f"paths.daily={tmp}/data/daily.parquet",
        f"paths.wide={tmp}/data/wide.parquet",
        f"paths.labels={tmp}/data/labels.parquet",
        f"paths.output_dir={tmp}/out",
        "model.n_layers=1", "model.d_model=32",
        "pretrain.epochs=1", "pretrain.max_samples_per_epoch=512", "pretrain.batch_size=128",
        "pretrain.joint.epochs=1", "pretrain.joint.max_samples_per_epoch=512",
        "finetune.epochs=1", "finetune.batch_size=128",
        "diagnostics.oof_folds=2",
        "gbdt.num_boost_round=50",
    ]
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--config", str(CONFIG), *extra, "--set", *sets]
    subprocess.run(cmd, check=True, cwd=ROOT)


def test_pipeline(tmp_path):
    t = str(tmp_path)
    _run("check_config.py", t)
    _run("make_synthetic_data.py", t, "--n-users", "400")
    _run("build_sequences.py", t)
    _run("gbdt_baseline.py", t)
    _run("pretrain.py", t)
    _run("linear_probe.py", t)
    _run("finetune.py", t, "--inputs", "wide,seq", "--init", "pretrained")
    _run("finetune.py", t, "--inputs", "wide", "--init", "scratch")
    _run("gbdt_fusion_diagnostic.py", t)
    _run("report.py", t)

    out = tmp_path / "out"
    assert (out / "pretrain" / "encoder.pt").exists()
    assert (out / "pretrain" / "encoder_joint.pt").exists()
    assert (out / "metrics" / "gbdt_wide.json").exists()
    assert (out / "report.md").exists()
    assert list(out.glob("finetune_*/scores.parquet"))
