# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Minimal pure-stdlib YAML reader for our structured `maintainer.yaml` configs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value == "":
        return None
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "None", "~"):
        return None
    if value.startswith('"') and value.endswith('"'):
        return json.loads(value)
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1].replace("''", "'")
    if value == "[]":
        return []
    if value == "{}":
        return {}
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [_parse_scalar(part) for part in inner.split(",")] if inner else []
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _tokenize_lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        out.append((indent, cleaned.lstrip(" ")))
    return out


def _parse_block(lines: list[tuple[int, str]], pos: int, indent: int) -> tuple[Any, int]:
    if pos >= len(lines):
        return None, pos
    _, first = lines[pos]
    if first.startswith("- "):
        items: list[Any] = []
        while pos < len(lines) and lines[pos][0] == indent and lines[pos][1].startswith("- "):
            rest = lines[pos][1][2:].strip()
            pos += 1
            if ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                k, _, v = rest.partition(":")
                item: dict[str, Any] = {}
                if v.strip() == "" and pos < len(lines) and lines[pos][0] > indent:
                    val, pos = _parse_block(lines, pos, lines[pos][0])
                    item[k.strip()] = val
                else:
                    item[k.strip()] = _parse_scalar(v)
                if pos < len(lines) and lines[pos][0] > indent:
                    extra, pos = _parse_block(lines, pos, lines[pos][0])
                    if isinstance(extra, dict):
                        item.update(extra)
                items.append(item)
            elif rest == "" and pos < len(lines) and lines[pos][0] > indent:
                val, pos = _parse_block(lines, pos, lines[pos][0])
                items.append(val)
            else:
                items.append(_parse_scalar(rest))
        return items, pos

    mapping: dict[str, Any] = {}
    while pos < len(lines) and lines[pos][0] == indent:
        text = lines[pos][1]
        if text.startswith("- "):
            break
        key, sep, rest = text.partition(":")
        if not sep:
            raise ValueError(f"Invalid YAML mapping line: {text!r}")
        key = key.strip()
        pos += 1
        if rest.strip() == "":
            if pos < len(lines) and lines[pos][0] > indent:
                val, pos = _parse_block(lines, pos, lines[pos][0])
                mapping[key] = val
            else:
                mapping[key] = None
        else:
            mapping[key] = _parse_scalar(rest)
    return mapping, pos


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping file using stdlib only (no PyYAML required)."""
    text = Path(path).read_text(encoding="utf-8")
    tokens = _tokenize_lines(text)
    if not tokens:
        return {}
    data, _ = _parse_block(tokens, 0, tokens[0][0])
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}")
    return data
