"""
Root CLI entry point for VERA.
Usage:
    python main.py run --query "..." --output outputs/report.json
    python main.py discover --query "..." --output outputs/discovery.json
    python main.py synthesize --input outputs/discovery.json --output outputs/synthesis.json
    python main.py verify --input outputs/synthesis.json --output outputs/verification.json
"""
import sys
from vera.cli import main

if __name__ == "__main__":
    main()
