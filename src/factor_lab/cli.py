import argparse

from factor_lab import __version__


def main() -> None:
    p = argparse.ArgumentParser(prog="factor-lab")
    p.add_argument("--version", action="store_true", help="print package version")
    args = p.parse_args()
    if args.version:
        print(__version__)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
