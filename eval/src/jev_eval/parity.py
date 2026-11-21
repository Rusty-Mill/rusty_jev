"""Parity check: do the Rust server's predictions match the Python implementation's?

Run `jev predict --model DIR --items FILE > rust.jsonl` (serve/), then
`jev-parity --model DIR --items FILE --rust rust.jsonl` from a clean checkout of the same
commit; or the same with `--blend FILE` for a fitted blend. A blend's model digest is the
sha256 of its blend.json, which in turn pins the readout's digest and may only name the
approved 35B server (`blend_file.APPROVED_SERVER`). Both sides call that server, so blend
parity also absorbs server-side nondeterminism and may need a looser `--tol`.

The Rust output opens with a receipt naming the build commit, the readout's artifact
digest and the items file's sha256. The check refuses to compare unless the build is this
clean checkout's HEAD, both digests match the bytes read here, and the prediction rows are
exactly the items, in file order. It then exits 1 when any probability differs by more
than `--tol` or any top choice differs.

This measures numerical agreement between two implementations of one model only. It says
nothing about the model's quality or whether the item set is the right one to judge it on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jev_eval.io import parse_items
from jev_eval.metrics import Vec, check_distribution, nll
from jev_eval.schema import Item
from jev_eval.server import stage_summary

# Top-level files a readout consumes; everything under encoder/ is consumed too (transformers
# reads its sidecars from there). Must match `TOP_FILES` in serve/jev/src/readout.rs.
TOP_FILES = ("readout.json", "readout_head.pt")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def consumed_files(model_dir: Path) -> list[str]:
    """`/`-separated relative paths of every file the readout consumes, sorted.

    Same contract as `read_artifacts` in serve/jev/src/readout.rs: the top-level files and
    everything under `encoder/` must be regular files or directories reached without
    following a symlink. A symlink or special file anywhere in that set is refused.
    """
    for rel in TOP_FILES:
        _require(model_dir / rel, stat.S_ISREG, "a regular file")
    encoder = model_dir / "encoder"
    _require(encoder, stat.S_ISDIR, "a directory")
    found: list[str] = []
    pending = [encoder]
    while pending:
        for path in pending.pop().iterdir():
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                found.append(path.relative_to(model_dir).as_posix())
            else:
                raise ValueError(f"{path} is a symlink or special file")
    return sorted([*TOP_FILES, *found])


def _require(path: Path, is_kind: Callable[[int], bool], what: str) -> None:
    """Refuse `path` unless it is itself (not through a symlink) of the given kind."""
    if not is_kind(path.lstat().st_mode):
        raise ValueError(f"{path} is not {what}")


def artifact_digest(model_dir: Path) -> str:
    """sha256 of the lines `"{relative path}\t{sha256 of file}\n"` over `consumed_files`."""
    manifest = "".join(f"{rel}\t{sha256_hex((model_dir / rel).read_bytes())}\n" for rel in consumed_files(model_dir))
    return sha256_hex(manifest.encode("utf-8"))


@dataclass(frozen=True)
class RustRun:
    """Parsed `jev predict` output: its receipt and the rows in output order."""

    receipt: dict[str, object]
    ids: tuple[str, ...]
    probs: tuple[Vec, ...]


def load_rust(path: Path) -> RustRun:
    """Read `jev predict` output; the first non-blank line must be the receipt."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "receipt" not in rows[0]:
        raise ValueError(f"{path}: first line is not a jev predict receipt")
    body = rows[1:]
    return RustRun(
        receipt=dict(rows[0]["receipt"]),
        ids=tuple(str(r["id"]) for r in body),
        probs=tuple(np.asarray(r["probs"], dtype=np.float64) for r in body),
    )


def check_binding(run: RustRun, items: Sequence[Item], model_digest: str, items_sha256: str) -> None:
    """Refuse a comparison whose Rust side was produced from other files or other rows."""
    receipt = run.receipt
    if receipt.get("model_digest") != model_digest:
        raise ValueError(f"model digest mismatch: rust {receipt.get('model_digest')}, here {model_digest}")
    if receipt.get("items_sha256") != items_sha256:
        raise ValueError(f"items file mismatch: rust {receipt.get('items_sha256')}, here {items_sha256}")
    expected = tuple(i.id for i in items)
    if receipt.get("items") != len(expected) or run.ids != expected:
        extra = sorted(set(run.ids) - set(expected))[:5]
        missing = sorted(set(expected) - set(run.ids))[:5]
        raise ValueError(
            f"rust rows are not the items in file order: {len(run.ids)} rows for {len(expected)} items, "
            f"extra {extra}, missing {missing}"
        )


REPO = Path(__file__).resolve().parents[3]


def local_build() -> str:
    """HEAD of this checkout; refuses a tree with uncommitted changes to tracked files."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{REPO} has uncommitted changes; parity needs a clean checkout")
    return git("rev-parse", "HEAD")


def check_build(receipt: dict[str, object], expected_commit: str) -> None:
    """Refuse Rust output from a dirty, unknown or different build than this checkout."""
    commit = str(receipt.get("git_commit"))
    if commit.endswith("-dirty") or commit == "unknown":
        raise ValueError(f"rust build {commit} is not a clean commit")
    if commit != expected_commit:
        raise ValueError(f"rust build {commit} is not this checkout's HEAD {expected_commit}")


@dataclass(frozen=True)
class Report:
    """How far two predictors' outputs are apart on the same items."""

    n: int
    max_abs_diff: float
    worst_id: str
    choice_mismatches: tuple[str, ...]
    nll_python: float
    nll_rust: float

    def ok(self, tol: float) -> bool:
        return self.max_abs_diff <= tol and not self.choice_mismatches

    def lines(self) -> list[str]:
        return [
            f"items {self.n}",
            f"max |p_python - p_rust| {self.max_abs_diff:.3e} (item {self.worst_id})",
            f"top choice mismatches {len(self.choice_mismatches)} {list(self.choice_mismatches)[:10]}",
            f"nll python {self.nll_python:.6f} rust {self.nll_rust:.6f}",
        ]


def compare(items: Sequence[Item], python: Callable[[Item], Vec], rust: Sequence[Vec]) -> Report:
    """Score every item with `python` and compare with `rust`, given in the same order."""
    if not items or len(items) != len(rust):
        raise ValueError(f"need equal, non-empty inputs; got {len(items)} items and {len(rust)} rust rows")
    py = [python(i) for i in items]
    for item, p, r in zip(items, py, rust, strict=True):
        for side, v in (("python", p), ("rust", r)):
            try:
                check_distribution(v, len(item.options))
            except ValueError as e:
                raise ValueError(f"item {item.id}: {side} breaks the probability contract: {e}") from e
    diffs = [float(np.max(np.abs(p - r))) for p, r in zip(py, rust, strict=True)]
    worst = int(np.argmax(diffs))
    targets = [np.asarray(i.target, dtype=np.float64) for i in items]
    return Report(
        n=len(items),
        max_abs_diff=diffs[worst],
        worst_id=items[worst].id,
        choice_mismatches=tuple(i.id for i, p, r in zip(items, py, rust, strict=True) if p.argmax() != r.argmax()),
        nll_python=nll(py, targets),
        nll_rust=nll(list(rust), targets),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="readout directory (as jev-train-readout writes it)")
    source.add_argument("--blend", type=Path, help="blend.json (as jev-fit-blend writes it)")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--rust", type=Path, required=True, help="output of `jev predict`")
    ap.add_argument("--tol", type=float, default=1e-4, help="largest allowed per-probability difference")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    items_bytes = args.items.read_bytes()
    items = parse_items(items_bytes.decode("utf-8"), str(args.items))
    run = load_rust(args.rust)
    check_build(run.receipt, local_build())
    kind = "blend" if args.blend else "readout"
    if run.receipt.get("model_kind") != kind:
        raise ValueError(f"rust scored a {run.receipt.get('model_kind')}, but --{'blend' if args.blend else 'model'} was given")
    from jev_eval.blend_file import MAX_BLEND_BYTES  # blend_file imports this module

    if args.blend and args.blend.stat().st_size > MAX_BLEND_BYTES:
        raise ValueError(f"{args.blend} is larger than {MAX_BLEND_BYTES} bytes")
    blend_bytes = args.blend.read_bytes() if args.blend else b""
    model_digest = sha256_hex(blend_bytes) if args.blend else artifact_digest(args.model)
    items_sha256 = sha256_hex(items_bytes)
    check_binding(run, items, model_digest, items_sha256)

    if args.blend:
        from jev_eval.blend_file import load_blend  # checks the approved server first

        predictor, server = load_blend(blend_bytes, args.blend.parent, threads=args.threads)
    else:
        from jev_eval.readout import load_predictor  # needs the llm extra

        predictor = load_predictor(args.model, threads=args.threads)
        if artifact_digest(args.model) != model_digest:
            raise ValueError(f"readout {args.model} changed while loading")
    started = time.monotonic()
    try:
        report = compare(items, predictor.predict, run.probs)
    except BaseException:  # a failed comparison still reports what it spent, marked partial
        print(stage_summary("python scoring", started, server.usage if args.blend else None, failed=True))
        raise
    print(stage_summary("python scoring", started, server.usage if args.blend else None, failed=False))
    print(f"rust build {run.receipt.get('git_commit')} (jev {run.receipt.get('jev_version')}), matches this checkout")
    print(f"model digest {model_digest}")
    print(f"items sha256 {items_sha256}")
    print("\n".join(report.lines()))
    print(f"rust scoring (receipt): {run.receipt.get('elapsed_s')}s" + (f"; 35B {run.receipt.get('llm')}" if args.blend else ""))
    ok = report.ok(args.tol)
    print("PASS" if ok else f"FAIL (tol {args.tol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
