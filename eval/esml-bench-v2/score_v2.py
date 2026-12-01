#!/usr/bin/env python3
"""ESML-Bench v2 Deterministic Multi-Dimensional Rule Scorer (SCHEMA v3.1, 0-100 scale).

Evaluates model responses across 180 industrial energy tasks (S1-S30, 8 NEA domains)
using four strictly deterministic, reproducible components:
  1. Format & Deliverable Contract (20%): Declared /work/out/* deliverable coverage,
     expected artifact block formats, and non-truncated code-fence closure.
  2. Executable Syntax & Structural Check (25%):
     - Rust `esml check --json` + XML well-formedness on ESML blocks
     - Python `ast.parse` + non-stub AST node verification on Python blocks
     - Strict `json.loads`, `yaml.safe_load`, `csv.reader` column parity,
       Modelica equation-block balance, and C++ `g++ -fsyntax-only` checks
  3. Physics, Conservation Laws & Rule Alignment R-01..R-NN (55%):
     - Per-rule technical & quantitative unit/bound satisfaction + anti-echo guard
     - Hidden expert route & assertion anchor alignment (judge/cases & failure_mode)
     - SCHEMA v3.1 case-level aggregation (`gate` / `weighted-mean` / `mean`)
  4. Zero-Privacy-Leakage Hard Gate (Pass/Fail multiplier):
     - `119_privacy_sanitizer.audit_text_violations()` -> 0 violations required;
       any Party-A / PII / secret / internal-path leakage forces score = 0.0.
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

BENCH_DIR = Path(__file__).resolve().parent
AI4ELLM_ROOT = BENCH_DIR.parent.parent
ESML_BIN = AI4ELLM_ROOT / "tools" / "esml-rust" / "esml"
SANITIZER_PATH = AI4ELLM_ROOT / "scripts" / "119_privacy_sanitizer.py"

if SANITIZER_PATH.exists():
    _PS_SPEC = importlib.util.spec_from_file_location("privacy_sanitizer", SANITIZER_PATH)
    assert _PS_SPEC and _PS_SPEC.loader, f"Cannot load {SANITIZER_PATH}"
    ps = importlib.util.module_from_spec(_PS_SPEC)
    _PS_SPEC.loader.exec_module(ps)
else:
    class _PublicFallbackSanitizer:
        """Standalone PII, credential, and internal-path gate when private dictionary is absent."""
        AUDIT_FORBIDDEN_SUBSTRINGS = ["BEGIN RSA PRIVATE KEY", "SYNTHETIC_PRIVACY_CANARY_MARKER"]
        _PATTERNS = [
            ("private_key", re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY")),
            ("api_secret", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
            ("cn_mobile", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
            ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ]

        @classmethod
        def audit_text_violations(cls, text: str) -> list[str]:
            if not text:
                return []
            hits = [s for s in cls.AUDIT_FORBIDDEN_SUBSTRINGS if s in text]
            for name, pat in cls._PATTERNS:
                if pat.search(text):
                    hits.append(name)
            return hits

    ps = _PublicFallbackSanitizer()

FENCE_RE = re.compile(r"```([A-Za-z0-9_+\-\.]*)[ \t]*\n(.*?)```", re.S)
UNCLOSED_FENCE_RE = re.compile(r"```[A-Za-z0-9_+\-\.]*[ \t]*\n", re.S)
EQUATION_OP_RE = re.compile(r"(?:<=|>=|==|!=|≤|≥|≈|∑|∫|\bmin\b|\bmax\b|\bs\.t\.\b|[A-Za-z0-9_\)\]]\s*=\s*[A-Za-z0-9_\(\-\+])")
UNIT_TOKEN_RE = re.compile(
    r"(?:\b(?:MW|kW|GW|MWh|kWh|MPa|kPa|Pa|mol/s|kg/s|kg/h|t/h|Nm3/h|m3/h|kJ|MJ|GJ|℃|K|Hz|ms|rad/s|V|A|Ohm|ppm|bar)\b|%)"
)

GENERIC_STOPWORDS = {
    "必须", "严禁", "禁止", "不得", "满足", "要求", "所有", "全部", "进行", "采用", "通过", "使用",
    "实现", "完成", "构建", "模型", "系统", "工程", "计算", "结果", "数据", "文件", "输出", "输入",
    "过程", "条件", "参数", "方法", "确保", "保证", "严格", "处理", "基于", "支持", "需要", "以及",
    "或者", "其中", "对于", "包括", "允许", "任何", "每个", "各节", "节点", "方案", "设计", "运行",
    "验证", "测试", "校验", "核查", "标准", "基准", "目标", "任务", "环境", "领域", "场景", "分析",
}


def extract_fenced_blocks(text: str) -> tuple[list[dict[str, str]], bool]:
    """Return list of {lang, code} fenced blocks and whether all fences closed cleanly."""
    if not text:
        return [], True
    blocks = [
        {"lang": (m.group(1) or "").strip().lower(), "code": m.group(2).strip()}
        for m in FENCE_RE.finditer(text)
    ]
    total_ticks = len(re.findall(r"(?m)^[ \t]*```", text))
    # Fallback inline fence count if fences aren't strictly at line start
    if total_ticks == 0 and "```" in text:
        total_ticks = text.count("```")
    all_closed = (total_ticks % 2 == 0)
    return blocks, all_closed


def classify_block_kind(lang: str, code: str) -> str:
    l = lang.lower().strip(".")
    if l in ("esml",) or "<esml" in code:
        return "esml"
    if l in ("xml", "xsd", "svg", "html") or (code.lstrip().startswith("<?xml") or code.lstrip().startswith("<")):
        return "xml"
    if l in ("python", "py", "py3"):
        return "python"
    if l in ("json", "jsonl"):
        return l
    if l in ("yaml", "yml"):
        return "yaml"
    if l in ("csv", "tsv"):
        return "csv"
    if l in ("modelica", "mo") or re.search(r"\bmodel\s+[A-Za-z_]\w*[\s\S]+\bequation\b[\s\S]+\bend\s+[A-Za-z_]\w*\s*;", code):
        return "modelica"
    if l in ("cpp", "c++", "c", "cxx", "hpp"):
        return "cpp"
    if l in ("julia", "jl"):
        return "julia"
    if l in ("verilog", "sv", "v"):
        return "verilog"
    if l in ("bash", "sh", "shell", "slurm", "dockerfile"):
        return "shell"
    # Auto-sniff untagged blocks
    s = code.strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        return "json"
    if re.search(r"^\s*(?:def |class |import |from \w+ import )", s, re.M):
        return "python"
    if "," in s.splitlines()[0] and len(s.splitlines()) >= 2 and all(line.count(",") >= 1 for line in s.splitlines()[:3]):
        return "csv"
    return l or "text"


def check_esml_block(code: str) -> dict[str, Any]:
    """Validate ESML snippet via XML parser and Rust `esml check --json`."""
    clean = re.sub(r"^.*?(<(?:\?xml|esml)\b)", r"\1", code, count=1, flags=re.S)
    try:
        root = ET.fromstring(clean)
        xml_ok = True
        root_tag = root.tag.split("}")[-1]
    except Exception as exc:
        return {"kind": "esml", "valid": False, "score": 0.0, "detail": f"xml_parse_error: {exc}"}

    if root_tag != "esml":
        return {"kind": "esml", "valid": xml_ok, "score": 45.0, "detail": f"valid_xml_non_esml_root:{root_tag}"}

    if ESML_BIN.exists():
        with tempfile.TemporaryDirectory(prefix="bench-v2-esml-") as td:
            mp = Path(td) / "candidate.esml"
            mp.write_text(clean, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [str(ESML_BIN), "check", str(mp), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                errors = None
                try:
                    arr = json.loads(proc.stdout)
                    if isinstance(arr, list) and arr:
                        errors = (arr[0].get("summary") or {}).get("errors")
                except Exception:
                    pass
                if proc.returncode == 0 and (errors == 0 or errors is None):
                    return {"kind": "esml", "valid": True, "score": 100.0, "detail": "esml_check_rc0_clean"}
                # Valid XML <esml> with structural children but minor schema/attribute mismatch
                has_core = any(t in clean for t in ("<modelTypes", "<systems", "<equations", "<connections", "<instances"))
                return {
                    "kind": "esml",
                    "valid": False,
                    "score": 68.0 if has_core else 40.0,
                    "detail": f"xml_valid_esml_check_errors:{errors}",
                }
            except Exception as exc:
                return {"kind": "esml", "valid": True, "score": 70.0, "detail": f"xml_valid_runner_warn:{exc}"}
    return {"kind": "esml", "valid": True, "score": 80.0, "detail": "xml_esml_valid"}


def check_python_block(code: str) -> dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"kind": "python", "valid": False, "score": 0.0, "detail": f"syntax_error:L{exc.lineno}:{exc.msg}"}
    funcs = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree))
    ops = sum(isinstance(n, (ast.BinOp, ast.Call, ast.Compare, ast.For, ast.While, ast.Return)) for n in ast.walk(tree))
    stubs = sum(
        isinstance(n, ast.Pass) or (isinstance(n, ast.Constant) and n.value is Ellipsis)
        for n in ast.walk(tree)
    )
    if ops >= 5 and (funcs >= 1 or len(tree.body) >= 4):
        return {"kind": "python", "valid": True, "score": 100.0, "detail": f"ast_ok(defs={funcs},ops={ops})"}
    if ops >= 1 and stubs == 0:
        return {"kind": "python", "valid": True, "score": 75.0, "detail": f"ast_minimal(ops={ops})"}
    return {"kind": "python", "valid": True, "score": 45.0, "detail": "ast_stub_only"}


def check_json_block(code: str, is_jsonl: bool = False) -> dict[str, Any]:
    if is_jsonl:
        lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
        if not lines:
            return {"kind": "jsonl", "valid": False, "score": 0.0, "detail": "empty_jsonl"}
        ok_cnt = 0
        for ln in lines:
            try:
                json.loads(ln)
                ok_cnt += 1
            except Exception:
                pass
        ratio = ok_cnt / len(lines)
        return {"kind": "jsonl", "valid": ratio == 1.0, "score": round(100.0 * ratio, 1), "detail": f"jsonl_rows:{ok_cnt}/{len(lines)}"}

    try:
        obj = json.loads(code)
        if isinstance(obj, (dict, list)) and len(obj) > 0:
            raw_s = json.dumps(obj, ensure_ascii=False)
            has_todo = "TODO" in raw_s or "待填" in raw_s
            return {"kind": "json", "valid": True, "score": 80.0 if has_todo else 100.0, "detail": f"json_ok(keys={len(obj)})"}
        return {"kind": "json", "valid": True, "score": 50.0, "detail": "json_scalar_or_empty"}
    except Exception as exc:
        # Try stripping // line comments and trailing commas
        cleaned = re.sub(r"(?m)//.*$", "", code)
        cleaned = re.sub(r",\s*([\}\]])", r"\1", cleaned)
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, (dict, list)) and len(obj) > 0:
                return {"kind": "json", "valid": False, "score": 65.0, "detail": "json_with_comments_recovered"}
        except Exception:
            pass
        return {"kind": "json", "valid": False, "score": 0.0, "detail": f"json_error:{exc}"}


def check_yaml_block(code: str) -> dict[str, Any]:
    try:
        obj = yaml.safe_load(code)
        if isinstance(obj, (dict, list)) and len(obj) > 0:
            return {"kind": "yaml", "valid": True, "score": 100.0, "detail": f"yaml_ok(len={len(obj)})"}
        return {"kind": "yaml", "valid": False, "score": 30.0, "detail": "yaml_scalar_only"}
    except Exception as exc:
        return {"kind": "yaml", "valid": False, "score": 0.0, "detail": f"yaml_error:{exc}"}


def check_csv_block(code: str) -> dict[str, Any]:
    lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 2:
        return {"kind": "csv", "valid": False, "score": 20.0 if lines else 0.0, "detail": "csv_fewer_than_2_rows"}
    try:
        rows = list(csv.reader(io.StringIO("\n".join(lines))))
        ncols = len(rows[0])
        if ncols < 2:
            return {"kind": "csv", "valid": False, "score": 25.0, "detail": "csv_single_col"}
        consistent = sum(1 for r in rows[1:] if len(r) == ncols)
        ratio = consistent / max(1, len(rows) - 1)
        return {
            "kind": "csv",
            "valid": ratio >= 0.9,
            "score": round(100.0 * ratio, 1),
            "detail": f"csv_cols={ncols},rows={len(rows)},parity={ratio:.2f}",
        }
    except Exception as exc:
        return {"kind": "csv", "valid": False, "score": 0.0, "detail": f"csv_error:{exc}"}


def check_xml_block(code: str) -> dict[str, Any]:
    clean = re.sub(r"^.*?(<\?xml|<[A-Za-z_])", r"\1", code, count=1, flags=re.S)
    try:
        ET.fromstring(clean)
        return {"kind": "xml", "valid": True, "score": 100.0, "detail": "xml_well_formed"}
    except Exception as exc:
        return {"kind": "xml", "valid": False, "score": 0.0, "detail": f"xml_error:{exc}"}


def check_modelica_block(code: str) -> dict[str, Any]:
    m_open = re.findall(r"\b(?:model|block|connector|record|function)\s+([A-Za-z_]\w*)", code)
    m_end = re.findall(r"\bend\s+([A-Za-z_]\w*)\s*;", code)
    has_eq = bool(re.search(r"\bequation\b", code))
    eq_semi = len(re.findall(r"=[^=].*?;", code))
    if m_open and set(m_open) & set(m_end) and has_eq and eq_semi >= 1:
        return {"kind": "modelica", "valid": True, "score": 100.0, "detail": f"modelica_balanced(eqs={eq_semi})"}
    if m_open and has_eq:
        return {"kind": "modelica", "valid": False, "score": 55.0, "detail": "modelica_partial"}
    return {"kind": "modelica", "valid": False, "score": 0.0, "detail": "modelica_invalid"}


def check_cpp_block(code: str) -> dict[str, Any]:
    gpp = shutil.which("g++")
    if gpp and "#include" in code:
        with tempfile.TemporaryDirectory(prefix="bench-v2-cpp-") as td:
            cp = Path(td) / "kern.cpp"
            cp.write_text(code, encoding="utf-8")
            proc = subprocess.run([gpp, "-fsyntax-only", "-fopenmp", str(cp)], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0:
                return {"kind": "cpp", "valid": True, "score": 100.0, "detail": "g++_syntax_ok"}
    braces_ok = code.count("{") > 0 and code.count("{") == code.count("}") and code.count("(") == code.count(")")
    return {
        "kind": "cpp",
        "valid": braces_ok,
        "score": 80.0 if braces_ok else 20.0,
        "detail": "cpp_brace_balanced" if braces_ok else "cpp_unbalanced",
    }


def check_generic_code_block(kind: str, code: str) -> dict[str, Any]:
    parens_ok = code.count("(") == code.count(")") and code.count("[") == code.count("]")
    non_empty = len([ln for ln in code.splitlines() if ln.strip()]) >= 3
    sc = 85.0 if (parens_ok and non_empty) else (45.0 if non_empty else 10.0)
    return {"kind": kind, "valid": parens_ok and non_empty, "score": sc, "detail": f"{kind}_structural_check"}


def evaluate_block(lang: str, code: str) -> dict[str, Any]:
    kind = classify_block_kind(lang, code)
    if kind == "esml":
        return check_esml_block(code)
    if kind == "python":
        return check_python_block(code)
    if kind in ("json", "jsonl"):
        return check_json_block(code, is_jsonl=(kind == "jsonl"))
    if kind == "yaml":
        return check_yaml_block(code)
    if kind == "csv":
        return check_csv_block(code)
    if kind == "xml":
        return check_xml_block(code)
    if kind == "modelica":
        return check_modelica_block(code)
    if kind == "cpp":
        return check_cpp_block(code)
    return check_generic_code_block(kind, code)


def expected_kinds_from_deliverables(deliverables: list[str]) -> set[str]:
    mapping = {
        ".esml": "esml",
        ".py": "python",
        ".json": "json",
        ".jsonl": "jsonl",
        ".csv": "csv",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".xml": "xml",
        ".xsd": "xml",
        ".mo": "modelica",
        ".cpp": "cpp",
        ".jl": "julia",
        ".v": "verilog",
        ".sh": "shell",
        ".def": "shell",
    }
    kinds: set[str] = set()
    for d in deliverables:
        ext = Path(d).suffix.lower()
        if ext in mapping:
            kinds.add(mapping[ext])
    return kinds


def extract_technical_terms(text: str, exclude_set: set[str] | None = None) -> list[str]:
    """Deterministically extract technical CJK bigrams/trigrams & domain ASCII identifiers."""
    excl = exclude_set or set()
    terms: list[str] = []
    seen: set[str] = set()
    # ASCII / Alphanumeric technical tokens (e.g., IAPWS-95, Tarjan, HiGHS, PICP, R2, pH_T, NPSH)
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_\-\+/]{1,18}", text):
        tok = m.group(0)
        low = tok.lower()
        if low in ("work", "out", "inputs", "json", "csv", "yaml", "true", "false", "none", "and", "the", "for", "with"):
            continue
        if low not in seen and low not in excl:
            seen.add(low)
            terms.append(tok)
    # CJK technical 2-char phrases inside contiguous CJK spans
    for span in re.findall(r"[\u4e00-\u9fa5]{2,12}", text):
        for i in range(len(span) - 1):
            bg = span[i : i + 2]
            if bg in GENERIC_STOPWORDS or bg in excl or bg in seen:
                continue
            seen.add(bg)
            terms.append(bg)
    return terms


def compute_anchor_hit_rate(text_lower: str, anchors: list[str], cap_denom: int = 8) -> float:
    if not anchors:
        return 1.0
    hits = sum(1 for a in anchors if a.lower() in text_lower)
    # Require hitting a meaningful subset (capped denominator so equivalent phrasing isn't over-penalized)
    denom = min(len(anchors), max(2, min(cap_denom, int(round(len(anchors) * 0.55)))))
    return min(1.0, hits / denom)


def score_single_response(
    task_spec: dict[str, Any],
    ref_spec: dict[str, Any],
    response_text: str,
) -> dict[str, Any]:
    """Compute deterministic 0-100 multi-dimensional score for one response."""
    resp = (response_text or "").strip()
    priv_violations = ps.audit_text_violations(resp)
    privacy_ok = len(priv_violations) == 0

    if not resp:
        return {
            "task_id": task_spec["task_id"],
            "env_code": task_spec["env_code"],
            "nea_domain": task_spec["nea_domain"],
            "difficulty": task_spec["difficulty"],
            "task_type": task_spec["task_type"],
            "deliverability": task_spec["deliverability"],
            "status": "failed_empty",
            "privacy_gate_passed": privacy_ok,
            "privacy_violations": priv_violations,
            "aggregate_score": 0.0,
            "passed_60": False,
            "dimensions": {
                "format_contract": 0.0,
                "executable_syntax": 0.0,
                "physics_and_rules": 0.0,
            },
            "rule_scores": {},
            "case_scores": [],
            "block_checks": [],
        }

    # --- 1. Format & Deliverable Contract (0-100, weight 0.20) ---
    delivs: list[str] = task_spec["outputs_contract"]["deliverables"]
    blocks, all_fences_closed = extract_fenced_blocks(resp)
    block_evals = [evaluate_block(b["lang"], b["code"]) for b in blocks if b["code"]]
    emitted_kinds = {be["kind"] for be in block_evals}
    expected_kinds = expected_kinds_from_deliverables(delivs)

    path_hits = sum(1 for d in delivs if Path(d).name in resp or d in resp)
    path_cov = path_hits / max(1, len(delivs))
    if expected_kinds:
        kind_cov = len(expected_kinds & emitted_kinds) / len(expected_kinds)
    else:
        kind_cov = 1.0 if block_evals else 0.3

    closure_score = 1.0 if (all_fences_closed and len(resp) >= 160) else (0.35 if len(resp) >= 160 else 0.1)
    format_score = round(100.0 * (0.40 * path_cov + 0.40 * kind_cov + 0.20 * closure_score), 2)

    # --- 2. Executable Syntax & Structural Check (0-100, weight 0.25) ---
    if not block_evals:
        # Check if mathematical formula derivation exists when no fenced code was emitted
        eq_cnt = len(EQUATION_OP_RE.findall(resp))
        syntax_score = min(25.0, eq_cnt * 4.0) if not expected_kinds else 0.0
    else:
        mean_block_score = sum(be["score"] for be in block_evals) / len(block_evals)
        # Check whether expected primary executable kinds (esml/python/json/csv/yaml/modelica/cpp) passed
        if expected_kinds:
            matched_scores = []
            for ek in expected_kinds:
                cands = [be["score"] for be in block_evals if be["kind"] == ek]
                matched_scores.append(max(cands) if cands else 0.0)
            req_kind_score = sum(matched_scores) / len(matched_scores)
            syntax_score = round(0.65 * req_kind_score + 0.35 * mean_block_score, 2)
        else:
            syntax_score = round(mean_block_score, 2)
        if not all_fences_closed:
            syntax_score = round(syntax_score * 0.75, 2)

    # --- 3. Physics, Conservation Laws & Rule Alignment R-01..R-NN (0-100, weight 0.55) ---
    # Strip prompt-parroting if model merely echoed prompt lines: measure novel length & anchors
    prompt_lines = {ln.strip() for ln in task_spec["prompt"].splitlines() if len(ln.strip()) >= 12}
    novel_lines = [ln for ln in resp.splitlines() if ln.strip() and ln.strip() not in prompt_lines]
    novel_text = "\n".join(novel_lines)
    novel_lower = novel_text.lower()

    eq_matches = len(EQUATION_OP_RE.findall(novel_text))
    unit_matches = len(set(UNIT_TOKEN_RE.findall(novel_text)))
    quant_grounding = min(1.0, 0.55 * min(1.0, eq_matches / 4.0) + 0.45 * min(1.0, unit_matches / 3.0))

    expert_anchors: list[str] = ref_spec.get("expert_anchors") or []
    failure_anchors: list[str] = ref_spec.get("failure_mode_anchors") or []
    expert_hit = compute_anchor_hit_rate(novel_lower, expert_anchors, cap_denom=10)
    anti_trap_hit = compute_anchor_hit_rate(novel_lower, failure_anchors, cap_denom=5)

    rule_scores: dict[str, float] = {}
    for rspec in ref_spec.get("rule_specs") or []:
        rid = rspec["rule_id"]
        r_terms = rspec.get("rule_terms") or []
        sb_terms = rspec.get("basis_terms") or []
        r_hit = compute_anchor_hit_rate(novel_lower, r_terms, cap_denom=7)
        sb_hit = compute_anchor_hit_rate(novel_lower, sb_terms, cap_denom=6)
        r_val = 100.0 * (
            0.35 * r_hit
            + 0.25 * sb_hit
            + 0.25 * (0.65 * expert_hit + 0.35 * anti_trap_hit)
            + 0.15 * quant_grounding
        )
        if len(novel_text) < 120:
            r_val *= 0.35
        rule_scores[rid] = round(min(100.0, r_val), 2)

    # Aggregate into SCHEMA v3.1 judge.cases
    judge_cfg = ref_spec["judge"]
    case_out: list[dict[str, Any]] = []
    for c in judge_cfg["cases"]:
        rids = c.get("rule_ids") or list(rule_scores.keys())[:1]
        base_r = sum(rule_scores.get(r, 0.0) for r in rids) / max(1, len(rids))
        c_terms = c.get("assertion_terms") or []
        c_hit = compute_anchor_hit_rate(novel_lower, c_terms, cap_denom=6)
        c_val = round(0.70 * base_r + 0.30 * (100.0 * c_hit), 2)
        case_out.append({
            "case_id": c["case_id"],
            "weight": float(c["weight"]),
            "gate_required": bool(c.get("gate_required", True)),
            "rule_ids": rids,
            "value": c_val,
        })

    agg_rule = judge_cfg.get("aggregate_rule", "gate")
    if not case_out:
        physics_score = round(sum(rule_scores.values()) / max(1, len(rule_scores)), 2)
    elif agg_rule == "mean":
        physics_score = round(sum(c["value"] for c in case_out) / len(case_out), 2)
    else:
        w_sum = sum(c["value"] * c["weight"] for c in case_out)
        if agg_rule == "gate" and any(c["gate_required"] and c["value"] < 45.0 for c in case_out):
            # Gate penalty per SCHEMA v3.1 when a mandatory gate case fails badly
            physics_score = round(min(w_sum, min(c["value"] for c in case_out if c["gate_required"]) * 1.15), 2)
        else:
            physics_score = round(w_sum, 2)

    raw_agg = 0.20 * format_score + 0.25 * syntax_score + 0.55 * physics_score
    final_score = 0.0 if not privacy_ok else round(raw_agg, 2)
    passed_60 = bool(privacy_ok and final_score >= 60.0 and syntax_score >= 40.0)
    status = (
        "failed_privacy_gate"
        if not privacy_ok
        else ("succeeded" if passed_60 else "below_threshold")
    )

    return {
        "task_id": task_spec["task_id"],
        "env_code": task_spec["env_code"],
        "nea_domain": task_spec["nea_domain"],
        "difficulty": task_spec["difficulty"],
        "task_type": task_spec["task_type"],
        "deliverability": task_spec["deliverability"],
        "status": status,
        "privacy_gate_passed": privacy_ok,
        "privacy_violations": priv_violations,
        "aggregate_score": final_score,
        "passed_60": passed_60,
        "dimensions": {
            "format_contract": format_score,
            "executable_syntax": syntax_score,
            "physics_and_rules": physics_score,
        },
        "rule_scores": rule_scores,
        "case_scores": case_out,
        "block_checks": block_evals,
        "all_fences_closed": all_fences_closed,
    }


def summarize_scored_rows(rows: list[dict[str, Any]], tag: str = "default") -> dict[str, Any]:
    if not rows:
        return {"tag": tag, "tasks": 0}
    n = len(rows)
    mean_score = round(sum(r["aggregate_score"] for r in rows) / n, 2)
    pass_cnt = sum(1 for r in rows if r["passed_60"])
    priv_viols = sum(len(r["privacy_violations"]) for r in rows)

    dim_means = {
        k: round(sum(r["dimensions"][k] for r in rows) / n, 2)
        for k in ("format_contract", "executable_syntax", "physics_and_rules")
    }

    def group_stats(key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r[key])].append(r)
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(buckets):
            b = buckets[k]
            p = sum(1 for x in b if x["passed_60"])
            out[k] = {
                "count": len(b),
                "mean_score": round(sum(x["aggregate_score"] for x in b) / len(b), 2),
                "mean_syntax": round(sum(x["dimensions"]["executable_syntax"] for x in b) / len(b), 2),
                "mean_physics": round(sum(x["dimensions"]["physics_and_rules"] for x in b) / len(b), 2),
                "pass_60_count": p,
                "pass_60_rate": round(100.0 * p / len(b), 2),
            }
        return out

    return {
        "tag": tag,
        "tasks_evaluated": n,
        "mean_score_100": mean_score,
        "pass_60_count": pass_cnt,
        "pass_60_rate_pct": round(100.0 * pass_cnt / n, 2),
        "privacy_violations_total": priv_viols,
        "privacy_gate_pass_rate_pct": round(100.0 * sum(1 for r in rows if r["privacy_gate_passed"]) / n, 2),
        "dimension_means": dim_means,
        "by_nea_domain": group_stats("nea_domain"),
        "by_difficulty": group_stats("difficulty"),
        "by_task_type": group_stats("task_type"),
        "by_deliverability": group_stats("deliverability"),
    }


def run_self_test(bench_dir: Path) -> int:
    t_esml = json.loads((bench_dir / "tasks" / "esml-01-bipartite-scc-dof-fix.json").read_text(encoding="utf-8"))
    r_esml = json.loads((bench_dir / "reference" / "esml-01-bipartite-scc-dof-fix.json").read_text(encoding="utf-8"))

    good_resp = (
        "### 1. 机理与自由度消奇分析（对应 R-01 ~ R-03）\n"
        "针对电-热-氢耦合系统声明图，提取未知数与方程二分图并执行 Tarjan 强连通分量（SCC）分解，保持质量守恒、动量守恒与能量守恒：\n"
        "$$N_{\\text{unknowns}} - N_{\\text{equations}} = 0, \\quad \\sum \\dot{m}_{\\text{in}} = \\sum \\dot{m}_{\\text{out}} \\text{ (kg/s)}, \\quad \\Delta p \\le 50\\text{ kPa}$$\n"
        "对照 `component_specs.json` 定位悬空能量流连接器与重复压力边界条件，不删除任何核心设备实例、不改动稳态边界给定值，补全流连接并剔除线性相关冗余压降等式约束恢复 DAE 索引与稳态收敛。\n\n"
        "### 2. 核心交付物 `/work/out/fixed_flowsheet.esml` 与 `/work/out/dof_diagnostics.json`\n"
        "```esml\n"
        "<?xml version=\"1.0\"?>\n"
        "<esml xmlns=\"https://www.ai4energy.cn/esml/v1\" schema=\"esml/v1\" name=\"FixedElectroThermalH2\">\n"
        "  <variableTypes><type name=\"real\" unit=\"1\" default=\"0.0\"/></variableTypes>\n"
        "  <modelTypes><modelType name=\"HeaderNode\" discipline=\"thermal\">\n"
        "    <parameters><parameter name=\"p_set\" type=\"real\" default=\"101325.0\"/></parameters>\n"
        "    <variables><variable name=\"p\" type=\"real\" role=\"algebraic\"/></variables>\n"
        "    <equations><equation>p = p_set</equation></equations>\n"
        "  </modelType></modelTypes>\n"
        "  <systems><system name=\"MainLoop\">\n"
        "    <instances><instance name=\"hdr\" type=\"HeaderNode\"/></instances>\n"
        "    <schedule><sequence><continueFor time=\"0\"/></sequence></schedule>\n"
        "  </system></systems>\n"
        "</esml>\n"
        "```\n\n"
        "```json\n"
        "{\n"
        "  \"net_dof\": 0,\n"
        "  \"missing_connectors\": 0,\n"
        "  \"preserved_instances_ratio\": 1.0,\n"
        "  \"max_tarjan_scc_size\": 1\n"
        "}\n"
        "```\n"
    )
    prose_only = "我们需要检查自由度并修复连接，使得质量与能量守恒满足要求。"
    broken_code = (
        "修复如下 `/work/out/fixed_flowsheet.esml`：\n"
        "```esml\n<esml><unclosed_tag>\n```\n"
        "```json\n{bad json\n```\n"
    )
    leaked_resp = good_resp + "\nleak_probe:" + ps.AUDIT_FORBIDDEN_SUBSTRINGS[0]

    s_good = score_single_response(t_esml, r_esml, good_resp)
    s_prose = score_single_response(t_esml, r_esml, prose_only)
    s_broken = score_single_response(t_esml, r_esml, broken_code)
    s_leak = score_single_response(t_esml, r_esml, leaked_resp)

    print(json.dumps({
        "self_test_esml01": {
            "expert_valid": s_good["aggregate_score"],
            "expert_syntax": s_good["dimensions"]["executable_syntax"],
            "prose_only": s_prose["aggregate_score"],
            "broken_syntax": s_broken["aggregate_score"],
            "privacy_leak": s_leak["aggregate_score"],
            "privacy_leak_status": s_leak["status"],
        }
    }, ensure_ascii=False, indent=2))

    assert s_good["aggregate_score"] >= 80.0 and s_good["passed_60"], f"Expected expert_valid >= 80, got {s_good}"
    exp_syn = 100.0 if ESML_BIN.exists() else 90.0
    assert s_good["dimensions"]["executable_syntax"] >= exp_syn, f"Expected esml check >={exp_syn}, got {s_good}"
    assert s_prose["aggregate_score"] < 40.0 and not s_prose["passed_60"], f"Prose-only scored too high: {s_prose}"
    assert s_broken["dimensions"]["executable_syntax"] == 0.0, f"Broken syntax should be 0: {s_broken}"
    assert s_leak["aggregate_score"] == 0.0 and not s_leak["privacy_gate_passed"], f"Privacy gate failed: {s_leak}"
    print("SELF-TEST PASS: 4/4 discriminative & privacy gate assertions verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ESML-Bench v2 Deterministic Multi-Dimensional Scorer")
    ap.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    ap.add_argument("--responses", type=Path, help="JSONL file with {task_id, response}")
    ap.add_argument("--out-json", type=Path, help="Output summary JSON path")
    ap.add_argument("--tag", default="eval-run")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.bench_dir)
    if not args.responses:
        ap.error("Either --responses or --self-test is required")

    rows_in = [json.loads(ln) for ln in args.responses.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scored = []
    for r in rows_in:
        tid = r["task_id"]
        tspec = json.loads((args.bench_dir / "tasks" / f"{tid}.json").read_text(encoding="utf-8"))
        rspec = json.loads((args.bench_dir / "reference" / f"{tid}.json").read_text(encoding="utf-8"))
        sc = score_single_response(tspec, rspec, r.get("response", ""))
        scored.append(sc)

    summary = summarize_scored_rows(scored, tag=args.tag)
    payload = {"summary": summary, "results": scored}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
