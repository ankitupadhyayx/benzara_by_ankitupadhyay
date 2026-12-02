"""Atomic file-writing utilities to prevent partially written output artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


def atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> Path:
    """Write text atomically using a temporary file in the target directory."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def atomic_write_bytes(target_path: Path, payload: bytes) -> Path:
    """Write binary payload atomically using a temporary file in the target directory."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=".bin.tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def atomic_write_json(target_path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Serialize payload to JSON and atomically replace target_path."""
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False, default=str)
    return atomic_write_text(target_path, serialized, encoding="utf-8")


def atomic_write_parquet(target_path: Path, dataframe: pd.DataFrame) -> Path:
    """Write a Pandas DataFrame to Parquet atomically via temporary file."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=".parquet.tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        dataframe.to_parquet(tmp_path, engine="pyarrow", index=False)
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path
