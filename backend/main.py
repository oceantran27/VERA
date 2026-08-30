"""
Root CLI entry point for VERA Multi-Agent System.
Usage:
    python main.py run --query "..." --output outputs/report.json
    python main.py search --query "..." --output outputs/papers.json
    python main.py extract --input outputs/papers.json --output outputs/extractions.json
    python main.py synthesize --input outputs/extractions.json --papers outputs/papers.json --output outputs/synthesis.json
    python main.py write --input outputs/synthesis.json --papers outputs/papers.json --output outputs/related_work.md
"""
import sys
from vera.cli import main

if __name__ == "__main__":
    main()
