"""Register the additional LIBERO robot in this process only."""

from pathlib import Path


def main():
    import robots
    from rpent.cli.main import main as run

    robots.__path__.append(str(Path(__file__).parent / "robots"))
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
