#!/usr/bin/env python3
"""Run the full C++/Python golden logits alignment loop.

Usage:
    python3 scripts/test_golden.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_cmd(args):
    result = subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"command failed: {' '.join(map(str, args))}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def default_binary():
    if os.name == "nt":
        candidates = [
            ROOT / "build" / "windows" / "mini-llama.exe",
            ROOT / "build" / "mini-llama.exe",
            ROOT / "build" / "mini-llama",
        ]
    else:
        candidates = [
            ROOT / "build" / "mini-llama",
            ROOT / "build" / "linux" / "mini-llama",
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def main():
    binary = os.environ.get("MINI_LLAMA_BIN")
    if not binary:
        binary = str(default_binary())
    binary = str(Path(binary).resolve())

    # Use an ASCII-only workspace path: MinGW std::filesystem cannot convert
    # non-ASCII temporary paths such as C:\Users\<中文用户名>\AppData.
    temp_parent = ROOT / "build"
    if not temp_parent.is_dir():
        temp_parent = ROOT
    with tempfile.TemporaryDirectory(prefix="golden-test-", dir=temp_parent) as tmp:
        out_dir = Path(tmp) / "golden"
        run_cmd([
            binary,
            "generate",
            "--config", "models/tiny/model.json",
            "--model", "models/tiny/model.bin",
            "--prompt", "hello",
            "--n-predict", "16",
            "--dump-logits", str(out_dir),
        ])
        run_cmd([
            sys.executable,
            "scripts/make_golden.py",
            "--config", "models/tiny/model.json",
            "--weights", "models/tiny/model.bin",
            "--prompt", "hello",
            "-n", "16",
            "--output-dir", str(out_dir),
        ])
        run_cmd([
            sys.executable,
            "scripts/compare_logits.py",
            "--cpp-dir", str(out_dir),
            "--py-dir", str(out_dir),
            "--vocab-size", "128",
        ])

    print("PASS golden_logits_alignment")


if __name__ == "__main__":
    main()
