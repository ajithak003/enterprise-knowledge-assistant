
"""Run the ingestion pipeline against one public documentation page."""

import json
import sys
from pathlib import Path

# The project uses a src/ layout; expose it when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from knowledge_assistant.ingestion.pipeline import IngestionPipeline


def main() -> None:
    url = "https://docs.python.org/3/tutorial/index.html"
    pipeline = IngestionPipeline()

    try:
        result = pipeline.ingest_url(url)
        print(json.dumps(result, indent=2))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
