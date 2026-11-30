"""Observe generation preparation without activating an index."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.generations import create_generation


def main() -> None:
    """Prepare two independant generation directories"""
    experiments_dir = (
        Path.cwd() / "data/output/experiments/incremental"
    )
    experiments_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=experiments_dir) as temporary:
        processed_dir = Path(temporary)

        first_reference, first_dir = create_generation(processed_dir)
        second_reference, second_dir = create_generation(processed_dir)

        print("First generation:", first_reference.generation_id)
        print("Second generation:", second_reference.generation_id)
        print("Different directories:", first_dir != second_dir)
        print("First directory exists:", first_dir.is_dir())
        print("Second directory exists", second_dir.is_dir())
        print(
            "Active reference exists:",
            (processed_dir / "current.json").exists(),
        )


if __name__ == "__main__":
    main()
