"""Deterministic code execution graders for LiveCodeBench and Polyglot Code (pure stdlib)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .math_mcq import strip_think_block


def extract_code_block(text: str | None, language: str = "python") -> str:
    """Extract the final fenced code block matching `language` after `</think>`."""
    vis = strip_think_block(text).strip()
    if not vis:
        return ""
    lang = (language or "python").lower()
    tag_map = {
        "python": r"(?:python|py|python3)",
        "javascript": r"(?:javascript|js|mjs)",
        "typescript": r"(?:typescript|ts|tsx)",
        "rust": r"(?:rust|rs)",
        "go": r"(?:go|golang)",
        "cpp": r"(?:cpp|c\+\+|cxx|cc)",
        "java": r"(?:java)",
    }
    tags = tag_map.get(lang, re.escape(lang))
    matches = re.findall(rf"```{tags}\s*\n(.*?)```", vis, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", vis, re.DOTALL)
    if generic:
        return generic[-1].strip()
    return ""


def _normalize_stdout(s: str) -> str:
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def _run_lcb_stdin_case(
    script_path: Path,
    case_input: str,
    expected_output: str,
    timeout_s: float,
    cwd: str,
) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            input=case_input,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except OSError as exc:
        return False, f"os_error:{exc}"

    if proc.returncode != 0:
        return False, f"runtime_error:rc={proc.returncode}"
    got = _normalize_stdout(proc.stdout)
    exp = _normalize_stdout(expected_output)
    if got == exp:
        return True, "ok"
    return False, "output_mismatch"


def _run_lcb_functional_case(
    td_path: Path,
    func_name: str,
    case_input: str,
    expected_output: str,
    timeout_s: float,
) -> tuple[bool, str]:
    driver = td_path / "_lcb_driver.py"
    driver.write_text(
        (
            "import json, sys\n"
            "import solution\n"
            "fn_name = sys.argv[1]\n"
            "raw_in = sys.stdin.read()\n"
            "lines = [ln for ln in raw_in.splitlines() if ln.strip()]\n"
            "args = [json.loads(ln) for ln in lines]\n"
            "if hasattr(solution, 'Solution'):\n"
            "    fn = getattr(solution.Solution(), fn_name)\n"
            "else:\n"
            "    fn = getattr(solution, fn_name)\n"
            "res = fn(*args)\n"
            "print(json.dumps(res, separators=(',', ':')))\n"
        ),
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(driver), func_name],
            input=case_input,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(td_path),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except OSError as exc:
        return False, f"os_error:{exc}"

    if proc.returncode != 0:
        return False, f"runtime_error:rc={proc.returncode}"
    got_raw = proc.stdout.strip()
    try:
        got_obj = json.loads(got_raw)
        exp_obj = json.loads(expected_output.strip())
        if got_obj == exp_obj:
            return True, "ok"
        return False, "output_mismatch"
    except Exception:
        if _normalize_stdout(got_raw) == _normalize_stdout(expected_output):
            return True, "ok"
        return False, "output_mismatch"


def grade_livecodebench(
    response: str | None,
    test_cases: Sequence[Dict[str, Any]],
    timeout_s: float = 5.0,
    func_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Grade a LiveCodeBench Python response against isolated stdin/functional test cases.

    Passes strictly iff 100% of test cases pass within `timeout_s`. Fail-closed on empty
    code, syntax error, empty test suite, timeout, or runtime exception.
    """
    code = extract_code_block(response, "python")
    if not code:
        return {"passed": False, "reason": "no_python_code_block", "extracted": None}
    if not test_cases:
        return {"passed": False, "reason": "no_test_cases", "extracted": None}

    with tempfile.TemporaryDirectory(prefix="clv1_lcb_") as td:
        td_path = Path(td)
        # Prepend common typing imports for LeetCode-style functional problems without breaking stdin scripts
        preamble = "from typing import Any, Dict, List, Optional, Set, Tuple\n"
        sol_path = td_path / "solution.py"
        sol_path.write_text(preamble + code + "\n", encoding="utf-8")

        # Syntax check first (fail-closed)
        try:
            compile(sol_path.read_text(encoding="utf-8"), str(sol_path), "exec")
        except SyntaxError as exc:
            return {"passed": False, "reason": f"syntax_error:{exc.msg}", "extracted": {"passed_cases": 0, "total_cases": len(test_cases)}}

        passed_cases = 0
        for idx, tc in enumerate(test_cases):
            ttype = str(tc.get("testtype", "stdin")).lower()
            tc_in = str(tc.get("input", ""))
            tc_out = str(tc.get("output", ""))
            if ttype == "functional":
                if not func_name:
                    return {
                        "passed": False,
                        "reason": "missing_func_name",
                        "extracted": {"passed_cases": passed_cases, "total_cases": len(test_cases)},
                    }
                ok, reason = _run_lcb_functional_case(td_path, func_name, tc_in, tc_out, timeout_s)
            else:
                ok, reason = _run_lcb_stdin_case(sol_path, tc_in, tc_out, timeout_s, td)
            if not ok:
                return {
                    "passed": False,
                    "reason": f"case_{idx}_{reason}",
                    "extracted": {"passed_cases": passed_cases, "total_cases": len(test_cases)},
                }
            passed_cases += 1

    return {
        "passed": True,
        "reason": "all_cases_passed",
        "extracted": {"passed_cases": passed_cases, "total_cases": len(test_cases)},
    }


def grade_polyglot_code(
    response: str | None,
    language: str,
    test_spec: Dict[str, Any],
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Deterministic code-block extraction + isolated test harness runner for Polyglot Code.

    Supports Python (`unittest`/`pytest`), JavaScript/TypeScript (`node --test`),
    Rust (`rustc --test`), Go (`go test`), C++ (`g++`), and Java (`javac`+`java`)
    when the corresponding runtime is available; strictly fail-closed on empty code,
    missing test harness, missing runtime, compilation failure, test failure, or timeout.
    """
    lang = (language or "").strip().lower()
    code = extract_code_block(response, lang)
    if not code:
        return {"passed": False, "reason": "no_code_block", "extracted": None}

    test_code = str(test_spec.get("test_code") or "")
    solution_filename = str(test_spec.get("solution_filename") or "")
    test_filename = str(test_spec.get("test_filename") or "")
    extra_files: Dict[str, str] = dict(test_spec.get("extra_files") or {})

    if not test_code.strip():
        return {"passed": False, "reason": "missing_test_code", "extracted": {"language": lang, "code_len": len(code)}}

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    with tempfile.TemporaryDirectory(prefix=f"clv1_pg_{lang}_") as td:
        td_path = Path(td)
        for rel_name, content in extra_files.items():
            dest = (td_path / rel_name).resolve()
            if td_path.resolve() not in dest.parents and dest != td_path.resolve():
                return {"passed": False, "reason": "invalid_extra_file_path", "extracted": None}
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")

        try:
            if lang == "python":
                sol_name = solution_filename or "solution.py"
                tst_name = test_filename or "test_solution.py"
                sol_p = td_path / sol_name
                tst_p = td_path / tst_name
                sol_p.parent.mkdir(parents=True, exist_ok=True)
                tst_p.parent.mkdir(parents=True, exist_ok=True)
                sol_p.write_text(code + "\n", encoding="utf-8")
                tst_p.write_text(test_code + "\n", encoding="utf-8")

                # Prefer pytest if installed, otherwise stdlib unittest
                if shutil.which("pytest"):
                    cmd = ["pytest", "-q", "--tb=short", "-o", f"cache_dir={td_path / '.pytest_cache'}", str(tst_p)]
                    proc = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=timeout_s)
                    passed = proc.returncode == 0 and ("passed" in proc.stdout)
                else:
                    cmd = [sys.executable, "-m", "unittest", str(tst_p)]
                    proc = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=timeout_s)
                    passed = proc.returncode == 0 and ("Ran " in proc.stderr) and ("Ran 0 tests" not in proc.stderr)
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={proc.returncode}",
                    "extracted": {"language": lang, "returncode": proc.returncode},
                }

            if lang in ("typescript", "javascript"):
                if not shutil.which("node"):
                    return {"passed": False, "reason": "runtime_unavailable:node", "extracted": {"language": lang}}
                ext = "ts" if lang == "typescript" else "js"
                sol_name = solution_filename or f"solution.{ext}"
                tst_name = test_filename or f"solution.test.{ext}"
                if not (td_path / "package.json").exists():
                    (td_path / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")
                sol_p = td_path / sol_name
                tst_p = td_path / tst_name
                sol_p.parent.mkdir(parents=True, exist_ok=True)
                tst_p.parent.mkdir(parents=True, exist_ok=True)
                sol_p.write_text(code + "\n", encoding="utf-8")
                tst_p.write_text(test_code + "\n", encoding="utf-8")
                proc = subprocess.run(
                    ["node", "--test", str(tst_p)],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                m_pass = re.search(r"#\s*pass\s+(\d+)", proc.stdout)
                m_fail = re.search(r"#\s*fail\s+(\d+)", proc.stdout)
                n_pass = int(m_pass.group(1)) if m_pass else 0
                n_fail = int(m_fail.group(1)) if m_fail else -1
                passed = proc.returncode == 0 and n_pass > 0 and n_fail == 0
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={proc.returncode}",
                    "extracted": {"language": lang, "returncode": proc.returncode},
                }

            if lang == "rust":
                if not shutil.which("rustc"):
                    return {"passed": False, "reason": "runtime_unavailable:rustc", "extracted": {"language": lang}}
                src_p = td_path / "lib.rs"
                bin_p = td_path / "test_bin"
                src_p.write_text(f"#![allow(dead_code)]\n{code}\n\n{test_code}\n", encoding="utf-8")
                comp = subprocess.run(
                    ["rustc", "--edition=2021", "--test", str(src_p), "-o", str(bin_p)],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if comp.returncode != 0:
                    return {
                        "passed": False,
                        "reason": f"compile_failed:rc={comp.returncode}",
                        "extracted": {"language": lang, "returncode": comp.returncode},
                    }
                run = subprocess.run([str(bin_p)], cwd=td, env=env, capture_output=True, text=True, timeout=timeout_s)
                m_res = re.search(r"test result:\s*ok\.\s*(\d+)\s+passed;\s*(\d+)\s+failed", run.stdout)
                n_pass = int(m_res.group(1)) if m_res else 0
                n_fail = int(m_res.group(2)) if m_res else -1
                passed = run.returncode == 0 and n_pass > 0 and n_fail == 0
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={run.returncode}",
                    "extracted": {"language": lang, "returncode": run.returncode},
                }

            if lang == "go":
                if not shutil.which("go"):
                    return {"passed": False, "reason": "runtime_unavailable:go", "extracted": {"language": lang}}
                sol_name = solution_filename or "solution.go"
                tst_name = test_filename or "solution_test.go"
                (td_path / sol_name).write_text(code + "\n", encoding="utf-8")
                (td_path / tst_name).write_text(test_code + "\n", encoding="utf-8")
                if not (td_path / "go.mod").exists():
                    (td_path / "go.mod").write_text("module evalpkg\n\ngo 1.21\n", encoding="utf-8")
                proc = subprocess.run(
                    ["go", "test", "-v", "./..."],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                passed = proc.returncode == 0 and ("PASS" in proc.stdout)
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={proc.returncode}",
                    "extracted": {"language": lang, "returncode": proc.returncode},
                }

            if lang == "cpp":
                compiler = shutil.which("g++") or shutil.which("clang++")
                if not compiler:
                    return {"passed": False, "reason": "runtime_unavailable:cpp", "extracted": {"language": lang}}
                sol_name = solution_filename or "solution.cpp"
                tst_name = test_filename or "test_solution.cpp"
                (td_path / sol_name).write_text(code + "\n", encoding="utf-8")
                (td_path / tst_name).write_text(test_code + "\n", encoding="utf-8")
                bin_p = td_path / "test_bin"
                comp = subprocess.run(
                    [compiler, "-std=c++17", str(td_path / sol_name), str(td_path / tst_name), "-o", str(bin_p)],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if comp.returncode != 0:
                    return {"passed": False, "reason": f"compile_failed:rc={comp.returncode}", "extracted": {"language": lang}}
                run = subprocess.run([str(bin_p)], cwd=td, env=env, capture_output=True, text=True, timeout=timeout_s)
                passed = run.returncode == 0
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={run.returncode}",
                    "extracted": {"language": lang, "returncode": run.returncode},
                }

            if lang == "java":
                if not (shutil.which("javac") and shutil.which("java")):
                    return {"passed": False, "reason": "runtime_unavailable:java", "extracted": {"language": lang}}
                sol_name = solution_filename or "Solution.java"
                tst_name = test_filename or "SolutionTest.java"
                sol_p = td_path / sol_name
                tst_p = td_path / tst_name
                sol_p.parent.mkdir(parents=True, exist_ok=True)
                tst_p.parent.mkdir(parents=True, exist_ok=True)
                sol_p.write_text(code + "\n", encoding="utf-8")
                tst_p.write_text(test_code + "\n", encoding="utf-8")
                comp = subprocess.run(
                    ["javac", str(sol_p), str(tst_p)],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if comp.returncode != 0:
                    return {"passed": False, "reason": f"compile_failed:rc={comp.returncode}", "extracted": {"language": lang}}
                main_class = tst_p.stem
                run = subprocess.run(
                    ["java", "-cp", str(tst_p.parent), main_class],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                passed = run.returncode == 0
                return {
                    "passed": passed,
                    "reason": "passed" if passed else f"test_failed:rc={run.returncode}",
                    "extracted": {"language": lang, "returncode": run.returncode},
                }

            return {"passed": False, "reason": f"unsupported_language:{lang}", "extracted": {"language": lang}}
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "timeout", "extracted": {"language": lang}}
        except OSError as exc:
            return {"passed": False, "reason": f"os_error:{exc}", "extracted": {"language": lang}}
