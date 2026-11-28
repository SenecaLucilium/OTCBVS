import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .batch import read_json, replay, run_batch
from .dataset import Dataset
from .transforms import TRANSFORMS


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="otcbvs", description="Аугментация RGB и тепловых последовательностей OTCBVS")
    commands = root.add_subparsers(dest="command")
    gui = commands.add_parser("gui", help="открыть настольное приложение")
    gui.add_argument("dataset", type=Path, nargs="?")
    demo = commands.add_parser("demo", help="сгенерировать учебный датасет без скачивания")
    demo.add_argument("output", type=Path)
    commands.add_parser("algorithms", help="показать описание и параметры алгоритмов")
    batch = commands.add_parser("batch", help="обработать датасет и сохранить манифест")
    batch.add_argument("dataset", type=Path)
    batch.add_argument("output", type=Path)
    batch.add_argument("--profile", choices=("none", "geometry", "full"), default="full")
    batch.add_argument("--config", type=Path, help="JSON-план вместо стандартного профиля")
    batch.add_argument("--seed", type=int, default=42)
    batch.add_argument("--copies", type=int, default=1)
    repeat = commands.add_parser("replay", help="воспроизвести файлы кадра из манифеста")
    repeat.add_argument("dataset", type=Path)
    repeat.add_argument("manifest", type=Path)
    repeat.add_argument("pair_id", help="идентификатор выходного кадра")
    repeat.add_argument("output", type=Path)
    evaluation = commands.add_parser("evaluate", help="сравнить детекцию в трёх режимах")
    evaluation.add_argument("dataset", type=Path)
    evaluation.add_argument("report", type=Path)
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.add_argument("--copies", type=int, default=1)
    evaluation.add_argument("--test-sequence", action="append", default=[])
    osu01 = commands.add_parser("import-osu01", help="импортировать извлечённые последовательности с groundTruth.txt")
    osu01.add_argument("source", type=Path)
    osu01.add_argument("output", type=Path)
    osu01.add_argument("--coordinates", choices=("matlab", "zero-inclusive", "half-open"), default="matlab")
    sequence = commands.add_parser("import-sequence", help="импортировать кадры одной последовательности, например OSU Dataset 03")
    sequence.add_argument("output", type=Path)
    sequence.add_argument("sequence")
    sequence.add_argument("--ir", type=Path, required=True)
    sequence.add_argument("--rgb", type=Path)
    sequence.add_argument("--cvml", type=Path)
    sequence.add_argument("--frame-offset", type=int, default=0)
    sequence.add_argument("--label", choices=("person", "vehicle"), default="person")
    sequence.add_argument("--append", action="store_true", help="добавить последовательность к уже подготовленному набору")
    return root


def execute(args):
    if args.command == "algorithms":
        return [transform.describe() for transform in TRANSFORMS]
    if args.command == "demo":
        from .demo import create_demo

        return create_demo(args.output)
    if args.command == "batch":
        from .pipeline import Plan, profile

        plan = Plan.from_dict(read_json(args.config)) if args.config else profile(args.profile)
        return run_batch(Dataset(args.dataset), args.output, plan, args.seed, args.copies)
    if args.command == "replay":
        result = replay(Dataset(args.dataset), args.manifest, args.pair_id, args.output)
        return {"output": result["output"], "files": result["output_files"]}
    if args.command == "evaluate":
        from .evaluation import evaluate, save_report

        report = evaluate(Dataset(args.dataset), args.seed, args.copies, tuple(args.test_sequence))
        save_report(args.report, report)
        return {"report": str(args.report), "roundtrip_passed": report["roundtrip_passed"], "modes": {mode: result["metrics"]["mAP@0.5"] for mode, result in report["modes"].items()}}
    if args.command == "import-osu01":
        from .importers import import_osu01

        return import_osu01(args.source, args.output, args.coordinates)
    if args.command == "import-sequence":
        from .importers import import_sequence

        return import_sequence(args.output, args.sequence, args.ir, args.rgb, args.cvml, args.frame_offset, args.label, args.append)
    import tkinter as tk

    from .gui import launch

    try:
        launch(getattr(args, "dataset", None))
    except tk.TclError as error:
        raise ValueError(f"Не удалось открыть Tkinter: {error}") from error
    return None


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        result = execute(args)
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError, ImportError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.command == "evaluate" and not result["roundtrip_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
