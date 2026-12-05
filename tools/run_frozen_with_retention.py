"""Run an immutable experiment with an external storage-only compatibility fix."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import sys


def main():
    retention, worker = (Path(arg).resolve(strict=True) for arg in sys.argv[1:3])
    sys.path[:0] = [str(worker.parent), str(worker.parent.parent / "src")]
    from third_eye.experiments import scale

    spec = spec_from_file_location("lonestar_checkpoint_retention", retention)
    if spec is None or spec.loader is None:
        raise ValueError("Missing storage compatibility module")
    operations = module_from_spec(spec)
    spec.loader.exec_module(operations)
    scale.compact_checkpoints = operations.compact_checkpoints
    sys.argv = [str(worker), *sys.argv[3:]]
    runpy.run_path(str(worker), run_name="__main__")


if __name__ == "__main__":
    main()
