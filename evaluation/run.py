"""
Main evaluation runner for Aster & Row support agent.
Executes both visible and extended test cases, outputs formatted metrics,
and saves results to evaluation/results.json.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any
import json
import sys
import time

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from agent.agent import SupportAgent
from agent.config import EVALUATION_DIR
from .evaluator import CaseEvaluator, CaseResult


def load_test_cases() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    visible_file = EVALUATION_DIR / "visible-cases.json"
    extended_file = EVALUATION_DIR / "extended-cases.json"

    visible_cases = []
    extended_cases = []

    if visible_file.exists():
        with open(visible_file, "r", encoding="utf-8") as f:
            visible_cases = json.load(f).get("cases", [])

    if extended_file.exists():
        with open(extended_file, "r", encoding="utf-8") as f:
            extended_cases = json.load(f).get("cases", [])

    return visible_cases, extended_cases


def run_evaluations(save_results: bool = True) -> Dict[str, Any]:
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Aster & Row AI Support Agent — Comprehensive Evaluation Suite[/bold cyan]\n"
            "[dim]Evaluating reliability, groundedness, privacy, tool precision, and source conflict handling[/dim]",
            border_style="cyan",
        )
    )

    agent = SupportAgent()
    evaluator = CaseEvaluator(agent)

    visible_cases, extended_cases = load_test_cases()
    all_cases = [("visible", c) for c in visible_cases] + [("extended", c) for c in extended_cases]

    category_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    suite_stats: Dict[str, Dict[str, int]] = {
        "visible": {"total": 0, "passed": 0},
        "extended": {"total": 0, "passed": 0},
    }

    results: List[CaseResult] = []
    start_time = time.time()

    # Results Table
    table = Table(title="Evaluation Case Results", header_style="bold magenta")
    table.add_column("Suite", style="dim", width=10)
    table.add_column("Case ID", style="bold", width=30)
    table.add_column("Category", style="cyan", width=22)
    table.add_column("Status", justify="center", width=10)
    table.add_column("Tool", style="yellow", width=14)
    table.add_column("Handoff", justify="center", width=10)
    table.add_column("Failed Assertions", style="red", width=35)

    for suite_name, case in all_cases:
        res = evaluator.evaluate_case(case)
        results.append(res)

        cat = res.category
        category_stats[cat]["total"] += 1
        suite_stats[suite_name]["total"] += 1

        if res.passed:
            category_stats[cat]["passed"] += 1
            suite_stats[suite_name]["passed"] += 1
            status_text = "[bold green]PASS[/bold green]"
            failed_str = "[dim]None[/dim]"
        else:
            status_text = "[bold red]FAIL[/bold red]"
            failed = [a.name for a in res.assertions if not a.passed]
            failed_str = ", ".join(failed)[:34] if failed else (res.error or "Unknown")

        tool_str = res.tool_called or "None"
        handoff_str = "[yellow]Yes[/yellow]" if res.final_handoff else "[dim]No[/dim]"

        table.add_row(
            suite_name.capitalize(),
            res.case_id,
            cat,
            status_text,
            tool_str,
            handoff_str,
            failed_str,
        )

    console.print(table)

    # Category Breakdown Table
    cat_table = Table(title="Performance Breakdown by Category", header_style="bold cyan")
    cat_table.add_column("Category", style="bold", width=26)
    cat_table.add_column("Passed / Total", justify="center", width=16)
    cat_table.add_column("Accuracy", justify="right", width=14)

    total_passed = sum(s["passed"] for s in suite_stats.values())
    total_cases = sum(s["total"] for s in suite_stats.values())

    for cat, stats in sorted(category_stats.items()):
        p = stats["passed"]
        t = stats["total"]
        pct = (p / t * 100) if t > 0 else 0
        pct_color = "green" if pct == 100 else ("yellow" if pct >= 80 else "red")
        cat_table.add_row(
            cat,
            f"{p} / {t}",
            f"[{pct_color}]{pct:.1f}%[/{pct_color}]",
        )

    console.print(cat_table)

    # Suite Summary
    vis_p, vis_t = suite_stats["visible"]["passed"], suite_stats["visible"]["total"]
    ext_p, ext_t = suite_stats["extended"]["passed"], suite_stats["extended"]["total"]
    duration = time.time() - start_time

    summary_text = (
        f"[bold]Visible Cases:[/bold] {vis_p}/{vis_t} ({(vis_p/vis_t*100) if vis_t else 0:.1f}%)\n"
        f"[bold]Extended Cases:[/bold] {ext_p}/{ext_t} ({(ext_p/ext_t*100) if ext_t else 0:.1f}%)\n"
        f"[bold]Total Accuracy:[/bold] {total_passed}/{total_cases} ({(total_passed/total_cases*100):.1f}%)\n"
        f"[bold]Execution Duration:[/bold] {duration:.2f}s"
    )

    border_color = "green" if total_passed == total_cases else "red"
    console.print(Panel(summary_text, title="Summary", border_style=border_color))

    # Export results to JSON
    report_dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cases": total_cases,
        "total_passed": total_passed,
        "overall_accuracy_pct": round((total_passed / total_cases * 100), 2) if total_cases else 0,
        "suites": suite_stats,
        "categories": dict(category_stats),
        "cases": [
            {
                "case_id": r.case_id,
                "category": r.category,
                "passed": r.passed,
                "tool_called": r.tool_called,
                "handoff": r.final_handoff,
                "citations": r.final_citations,
                "failed_assertions": [a.name for a in r.assertions if not a.passed],
                "error": r.error,
            }
            for r in results
        ],
    }

    if save_results:
        results_file = EVALUATION_DIR / "results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2)
        console.print(f"[dim]Results saved to {results_file}[/dim]\n")

    return report_dict


if __name__ == "__main__":
    report = run_evaluations()
    # Exit with code 0 if all pass, 1 if any fail
    if report["total_passed"] < report["total_cases"]:
        sys.exit(1)
    sys.exit(0)
