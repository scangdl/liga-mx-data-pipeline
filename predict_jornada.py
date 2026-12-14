#!/usr/bin/env python3
"""Compatibility entry point for the maintained BTTS prediction CLI."""

from liga_mx.cli.commands import predict


def main() -> None:
    predict(config=None, market="btts", output=None)


if __name__ == "__main__":
    main()
