"""配置读取：YAML -> 支持属性访问的字典，命令行可用 a.b.c=值 覆盖。"""

from __future__ import annotations

from pathlib import Path

import yaml


class AttrDict(dict):
    """可以用 cfg.a.b 访问的字典。"""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(obj):
    if isinstance(obj, dict):
        return AttrDict({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _unwrap(obj):
    if isinstance(obj, dict):
        return {k: _unwrap(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unwrap(v) for v in obj]
    return obj


def load_config(path: str | Path, overrides: list[str] | None = None) -> AttrDict:
    """读取配置。overrides 形如 ["model.type=gru", "pretrain.epochs=1"]。"""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"覆盖项格式应为 key=value：{ov}")
        key, raw = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return _wrap(cfg)


def dump_config(cfg: AttrDict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_unwrap(cfg), f, allow_unicode=True, sort_keys=False)


def output_dir(cfg: AttrDict, *sub: str) -> Path:
    p = Path(cfg.paths.output_dir, *sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seq_cache_dir(cfg: AttrDict) -> Path:
    return Path(cfg.paths.get("seq_cache") or Path(cfg.paths.output_dir) / "seq_cache")
