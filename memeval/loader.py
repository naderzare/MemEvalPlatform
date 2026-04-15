"""Discover and load memory system adapters.

Three loading strategies:

1. **By name** — ``load_adapter_by_name("simple_agent")`` looks for
   ``systems/simple_agent/adapter.py`` inside the project.
2. **By path** — ``load_adapter_from_path("/abs/path/to/adapter.py")``
   loads from any location on disk (solves the "my code lives elsewhere"
   problem).
3. **By URL**  — The caller constructs an :class:`~memeval.http_adapter.HttpMemoryAdapter`
   directly; no discovery is needed.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

from memeval.types import MemorySystemAdapter


def load_adapter_from_path(path: str | Path) -> MemorySystemAdapter:
    """Import *path* as a Python module and return the first adapter found.

    The module is scanned for concrete subclasses of
    :class:`MemorySystemAdapter`.  The **first** one discovered is
    instantiated (with no arguments) and returned.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If no ``MemorySystemAdapter`` subclass is found in the module.
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Adapter file not found: {path}")

    # Ensure the adapter's parent directory is on sys.path so that
    # relative imports within the adapter's package work.
    parent_dir = str(path.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    module_name = f"_memeval_ext_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create import spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Find the first concrete MemorySystemAdapter subclass.
    for _name, obj in inspect.getmembers(module, inspect.isclass):
        if (
            issubclass(obj, MemorySystemAdapter)
            and obj is not MemorySystemAdapter
            and not inspect.isabstract(obj)
        ):
            return obj()

    raise ValueError(
        f"No concrete MemorySystemAdapter subclass found in {path}.\n"
        "Your adapter.py must define a class that inherits from "
        "memeval.types.MemorySystemAdapter and implements all abstract methods."
    )


def load_adapter_by_name(name: str) -> MemorySystemAdapter:
    """Load a built-in adapter from ``systems/<name>/adapter.py``.

    The *systems/* directory is located relative to the project root
    (one level above the ``memeval/`` package).
    """
    project_root = Path(__file__).resolve().parent.parent
    adapter_path = project_root / "systems" / name / "adapter.py"
    if not adapter_path.exists():
        available = _list_builtin_systems(project_root)
        raise FileNotFoundError(
            f"System {name!r} not found at {adapter_path}\n"
            f"Available built-in systems: {', '.join(available) or '(none)'}"
        )
    return load_adapter_from_path(adapter_path)


def list_builtin_systems() -> list[str]:
    """Return names of all built-in systems under ``systems/``."""
    project_root = Path(__file__).resolve().parent.parent
    return _list_builtin_systems(project_root)


def _list_builtin_systems(project_root: Path) -> list[str]:
    systems_dir = project_root / "systems"
    if not systems_dir.is_dir():
        return []
    return sorted(
        d.name
        for d in systems_dir.iterdir()
        if d.is_dir() and (d / "adapter.py").exists()
    )
