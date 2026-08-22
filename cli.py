"""
Interactive Command Line Interface for Aster & Row Support Agent.
Usage:
    python cli.py [--debug]
"""

import sys
import argparse
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text
from rich.prompt import Prompt

from agent.agent import SupportAgent
from agent.config import DEBUG_MODE


def main():
    parser = argparse.ArgumentParser(description="Aster & Row Customer Support Agent CLI")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()

    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Aster & Row — AI Customer Support Assistant[/bold cyan]\n"
            "[dim]Ask policy questions, check order status, or type 'exit' / 'quit' to end session.[/dim]\n"
            f"[dim]Debug Mode: {'[green]ON[/green]' if args.debug or DEBUG_MODE else '[dim]OFF[/dim]'}[/dim]",
            border_style="cyan",
        )
    )

    agent = SupportAgent()
    session = agent.session_manager.get_or_create()

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                console.print("[cyan]Thank you for visiting Aster & Row. Goodbye![/cyan]")
                break
            if user_input.lower() == "clear":
                session = agent.session_manager.get_or_create()
                console.print("[dim]Session reset.[/dim]")
                continue

            response = agent.process_message(user_input, session_id=session.session_id)

            # Format response
            console.print(f"\n[bold magenta]Aster & Row Support[/bold magenta] [dim]({response.trace_id})[/dim]:")
            console.print(Markdown(response.response))

            if response.citations:
                cite_text = " ".join([f"[bold blue]{c}[/bold blue]" for c in response.citations])
                console.print(f"\n[bold]Citations:[/bold] {cite_text}")

            if response.handoff:
                console.print(
                    Panel(
                        "[bold yellow]⚠️ Human Support Escalation Recommended[/bold yellow]\n"
                        "An Aster & Row support specialist is available to finalize this request.",
                        border_style="yellow",
                    )
                )

            if (args.debug or DEBUG_MODE) and response.tool_called:
                console.print(
                    f"[dim yellow]🛠️ Tool Call:[/dim yellow] {response.tool_called}({response.tool_arguments})"
                )

        except KeyboardInterrupt:
            console.print("\n[cyan]Session ended. Goodbye![/cyan]")
            break
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")


if __name__ == "__main__":
    main()
