"""Environment diagnostics CLI command."""

from __future__ import annotations

import json

import click

from .main import main


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON")
def doctor(as_json: bool) -> None:
    """Diagnose the local Headroom runtime and optional capabilities.

    \b
    Checks:
    - Python runtime support
    - Native Rust extension availability
    - Optional extras needed for proxy, MCP, ML, code, and memory features
    - Runnable CLI surfaces in the current install

    \b
    Examples:
        headroom doctor          Show a human-readable readiness report
        headroom doctor --json   Emit diagnostics as JSON
    """
    from . import _diagnostics as diagnostics

    runtime = diagnostics.python_runtime()
    native = diagnostics.native_core()
    caps = diagnostics.capabilities()
    summary = diagnostics.capability_summary(caps)
    report = {
        "version": diagnostics.headroom_version(),
        "runtime": runtime,
        "native": native,
        "capabilities": caps,
        "capability_summary": summary,
    }

    if as_json:
        click.echo(json.dumps(report, indent=2))
        if not runtime["supported"]:
            click.get_current_context().exit(1)
        return

    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print(f"[bold]Headroom doctor[/bold] [dim]{report['version']}[/dim]")

    console.print("\n[bold]Runtime[/bold]")
    runtime_status = "OK" if runtime["supported"] else "Unsupported"
    console.print(f"Python: {runtime['version']} ({runtime_status})")
    console.print(f"Supported range: {runtime['supported_range']}")
    console.print(f"Platform: {runtime['platform']}")
    console.print(f"Executable: {runtime['executable']}")
    if runtime.get("note"):
        console.print(f"Note: {runtime['note']}")

    console.print("\n[bold]Native extension[/bold]")
    native_status = "present" if native["present"] else "missing/broken"
    console.print(f"headroom._core: {native_status}")
    # markup=False so bracketed substrings (e.g. exception reprs) are not
    # parsed as Rich style tags and silently dropped.
    console.print(f"Detail: {native['detail']}", markup=False)

    console.print("\n[bold]Extras & capabilities[/bold]")
    table = Table(show_header=True)
    table.add_column("feature")
    table.add_column("status")
    for cap in caps:
        available = bool(cap["available"])
        table.add_row(
            str(cap["feature"]),
            "available" if available else "missing",
        )
    console.print(table)

    # Install hints go on their own full-width lines so the commands are
    # never truncated by the table's column sizing.
    missing = [cap for cap in caps if not cap["available"]]
    if missing:
        console.print("\n[bold]Enable missing features[/bold]")
        for cap in missing:
            # markup=False so the `[extra]` in the pip command is not parsed
            # as a Rich style tag and stripped from the output.
            console.print(f"{cap['feature']}: {cap['install']}", markup=False)

    console.print("\n[bold]Capability summary[/bold]")
    console.print(", ".join(summary))

    if not runtime["supported"]:
        click.get_current_context().exit(1)
