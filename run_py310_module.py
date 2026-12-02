"""Thin shim: run a dotted module name as __main__, forwarding sys.argv[1:]."""

import datetime
import enum
import runpy
import sys
import typing


def _install_py310_backports() -> None:
    if not hasattr(datetime, "UTC"):
        datetime.UTC = datetime.timezone.utc  # type: ignore[attr-defined]  # noqa: UP017
    if not hasattr(enum, "StrEnum"):

        class _StrEnum(str, enum.Enum):  # noqa: UP042
            def __str__(self) -> str:
                return str(self.value)

        enum.StrEnum = _StrEnum  # type: ignore[misc,attr-defined]
    if not hasattr(typing, "Self"):
        try:
            from typing_extensions import Self  # noqa: UP035

            typing.Self = Self  # type: ignore[attr-defined]
        except ImportError:
            pass
    if "tomllib" not in sys.modules:
        try:
            import tomllib  # noqa: F401
        except ModuleNotFoundError:
            try:
                import tomli as tomllib

                sys.modules["tomllib"] = tomllib
            except ModuleNotFoundError:
                pass


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: run_py310_module.py <module.path> [args...]", file=sys.stderr)
        sys.exit(1)
    _install_py310_backports()
    mod = sys.argv[1]
    # Remove the shim itself from argv so the target module sees clean args.
    sys.argv = sys.argv[1:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
