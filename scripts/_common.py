"""脚本公共部分：把 src 加入路径，解析 --config 和 --set 覆盖项。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churnseq.config import load_config  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "configs" / "synthetic_cpu.yaml"), help="配置文件")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆盖配置，例如 model.type=gru")
    return p


def config_from(args):
    return load_config(args.config, args.set)
