import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from knowledge_assistant.generation.llm_client import OllamaLLMClient


def main() -> None:
    client = OllamaLLMClient()

    answer = client.generate(
        prompt="Explain Python exceptions in three short bullet points.",
        system="You are a concise technical assistant.",
    )

    print(answer)


if __name__ == "__main__":
    main()
