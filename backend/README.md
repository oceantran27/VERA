# VERA Backend

VERA (Evidence-Based Scientific Claim Verification System) backend application built with FastAPI.

## Project Structure

This project follows a 3-layered architecture layout:

- **Layer 1 (Discovery)**: Query decomposition, paper candidate retrieval, relevance ranking, and metadata caching.
- **Layer 2 (Synthesis)**: PDF parsing, structured extraction, paper clustering, comparison table building, and synthesis.
- **Layer 3 (Verification)**: Bibliographic validation, claim segmentation, evidence retrieval, entailment judging, conflict detection, and explanation generation.

## Setup and Installation

1. Install dependencies via poetry:
   ```bash
   poetry install
   ```
2. Copy `.env.example` to `.env` and fill in the required API keys and URLs.
3. Start the application:
   ```bash
   uvicorn app.main:app --reload
   ```
