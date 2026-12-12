"""Git repository storage audit, compaction, backup, and maintenance CLI.

Provides safe, non-destructive compaction (repacking with zlib compression and
wide delta windows), orphaned submodule cleanup, and storage health checks for
``.git``. Designed to be called from ``Makefile`` targets (``make git-audit``,
``make git-compact``, ``make git-backup``) and as a lightweight post-maintenance
threshold guard.
"""

import argparse
from dataclasses import dataclass
import datetime
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_GIT_DIR = ".git"

# Repo-local git settings that prevent uncompressed packs, multi-pack base
# duplication, and narrow delta windows across simulation assets and YAMLs.
RECOMMENDED_GIT_CONFIG: Dict[str, str] = {
    "core.compression": "-1",
    "pack.compression": "6",
    "pack.window": "250",
    "pack.depth": "50",
    "gc.autoPackLimit": "2",
    "gc.auto": "256",
}

DEFAULT_MAX_PACKS = 3
DEFAULT_MAX_LOOSE_MIB = 50.0
DEFAULT_WARN_MIB = 400.0
DEFAULT_REPACK_WINDOW = 250
DEFAULT_REPACK_DEPTH = 50

ACTIVE_PROCESS_MARKERS = (
    "auto_evolve.py",
    "parallel_evolve.py",
)


@dataclass
class RepoStats:
  """Snapshot of storage and configuration metrics for a git directory."""

  name: str
  git_dir: Path
  total_bytes: int
  pack_count: int
  size_pack_kib: int
  loose_count: int
  loose_kib: int
  core_compression: Optional[int]
  pack_window: Optional[int]
  orphaned_modules: List[Tuple[str, int]]

  @property
  def total_mib(self) -> float:
    """Returns total on-disk directory size in MiB."""
    return self.total_bytes / (1024.0 * 1024.0)

  @property
  def size_pack_mib(self) -> float:
    """Returns packed object storage size in MiB."""
    return self.size_pack_kib / 1024.0

  @property
  def loose_mib(self) -> float:
    """Returns loose object storage size in MiB."""
    return self.loose_kib / 1024.0

  @property
  def orphaned_modules_mib(self) -> float:
    """Returns total size of orphaned .git/modules/* directories in MiB."""
    return sum(sz for _, sz in self.orphaned_modules) / (1024.0 * 1024.0)


def _git_cmd(
    git_dir: Path,
    work_tree: Optional[Path],
    args: Sequence[str],
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
  """Executes a git command against ``git_dir`` and returns stdout/stderr."""
  cmd = ["git", f"--git-dir={git_dir}"]
  if work_tree is not None:
    cmd.append(f"--work-tree={work_tree}")
  cmd.extend(args)
  return subprocess.run(
      cmd,
      check=check,
      capture_output=True,
      text=True,
  )


def compute_dir_size_bytes(path: Path) -> int:
  """Recursively computes total file byte size under ``path``."""
  if not path.exists():
    return 0
  total = 0
  for root, _, filenames in os.walk(path):
    for fname in filenames:
      fpath = os.path.join(root, fname)
      try:
        if not os.path.islink(fpath):
          total += os.path.getsize(fpath)
      except OSError:
        continue
  return total


def parse_count_objects(stdout: str) -> Dict[str, int]:
  """Parses ``git count-objects -v`` key-value output into integers."""
  parsed: Dict[str, int] = {}
  for line in stdout.splitlines():
    if ":" not in line:
      continue
    key, raw_val = line.split(":", 1)
    key = key.strip()
    raw_val = raw_val.strip()
    try:
      parsed[key] = int(raw_val)
    except ValueError:
      continue
  return parsed


def _read_git_int_config(git_dir: Path, key: str) -> Optional[int]:
  """Reads an effective integer git config value, or None if unset."""
  proc = _git_cmd(git_dir, None, ["config", "--get", key], check=False)
  if proc.returncode != 0:
    return None
  try:
    return int(proc.stdout.strip())
  except ValueError:
    return None


def find_orphaned_submodules(
    repo_root: Path,
    git_dir: Path,
) -> List[Tuple[str, int]]:
  """Finds ``.git/modules/*`` entries not referenced by ``.gitmodules``."""
  modules_dir = git_dir / "modules"
  if not modules_dir.is_dir():
    return []

  active_names = set()
  gitmodules = repo_root / ".gitmodules"
  if gitmodules.is_file():
    proc = subprocess.run(
        [
            "git",
            "config",
            "--file",
            str(gitmodules),
            "--get-regexp",
            r"^submodule\..*\.path$",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
      for line in proc.stdout.splitlines():
        key = line.split(" ", 1)[0]
        if key.startswith("submodule.") and key.endswith(".path"):
          active_names.add(key[len("submodule."):-len(".path")])

  orphaned: List[Tuple[str, int]] = []
  for entry in sorted(modules_dir.iterdir()):
    if entry.is_dir() and entry.name not in active_names:
      orphaned.append((entry.name, compute_dir_size_bytes(entry)))
  return orphaned


def prune_orphaned_submodules(
    repo_root: Path,
    git_dir: Path,
) -> Tuple[List[str], int]:
  """Removes orphaned ``.git/modules/*`` directories and config sections."""
  orphaned = find_orphaned_submodules(repo_root, git_dir)
  removed: List[str] = []
  reclaimed_bytes = 0
  for name, size_bytes in orphaned:
    mod_path = git_dir / "modules" / name
    shutil.rmtree(mod_path)
    _git_cmd(
        git_dir,
        None,
        ["config", "--local", "--remove-section", f"submodule.{name}"],
        check=False,
    )
    removed.append(name)
    reclaimed_bytes += size_bytes
    logger.info(
        "Removed orphaned submodule metadata .git/modules/%s (%.1f MiB).",
        name,
        size_bytes / (1024.0 * 1024.0),
    )

  modules_dir = git_dir / "modules"
  if modules_dir.is_dir() and not any(modules_dir.iterdir()):
    modules_dir.rmdir()

  return removed, reclaimed_bytes


def clean_stale_rebase_head(git_dir: Path) -> bool:
  """Removes a stale ``REBASE_HEAD`` when no rebase is in progress."""
  rebase_head = git_dir / "REBASE_HEAD"
  if not rebase_head.is_file():
    return False
  if (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists():
    return False
  rebase_head.unlink()
  logger.info("Removed stale %s (no active rebase directory).", rebase_head)
  return True


def collect_repo_stats(
    name: str,
    repo_root: Path,
    git_dir: Path,
) -> RepoStats:
  """Collects disk usage, object counts, and compression config for a repo."""
  total_bytes = compute_dir_size_bytes(git_dir)
  proc = _git_cmd(git_dir, None, ["count-objects", "-v"])
  counts = parse_count_objects(proc.stdout)
  return RepoStats(
      name=name,
      git_dir=git_dir,
      total_bytes=total_bytes,
      pack_count=counts.get("packs", 0),
      size_pack_kib=counts.get("size-pack", 0),
      loose_count=counts.get("count", 0),
      loose_kib=counts.get("size", 0),
      core_compression=_read_git_int_config(git_dir, "core.compression"),
      pack_window=_read_git_int_config(git_dir, "pack.window"),
      orphaned_modules=find_orphaned_submodules(repo_root, git_dir),
  )


def evaluate_warnings(
    stats: RepoStats,
    max_packs: int = DEFAULT_MAX_PACKS,
    max_loose_mib: float = DEFAULT_MAX_LOOSE_MIB,
    warn_total_mib: float = DEFAULT_WARN_MIB,
) -> List[str]:
  """Evaluates storage health thresholds and returns warning strings."""
  warnings: List[str] = []
  if stats.core_compression == 0:
    warnings.append(
        f"{stats.name}: core.compression=0 disables zlib compression.")
  if stats.pack_count >= max_packs:
    warnings.append(f"{stats.name}: {stats.pack_count} fragmented packs "
                    f"(threshold >= {max_packs}).")
  if stats.loose_mib >= max_loose_mib:
    warnings.append(
        f"{stats.name}: {stats.loose_mib:.1f} MiB in {stats.loose_count} "
        f"loose objects (threshold >= {max_loose_mib:.0f} MiB).")
  if stats.orphaned_modules:
    names = ", ".join(n for n, _ in stats.orphaned_modules)
    warnings.append(
        f"{stats.name}: orphaned .git/modules ({names}) using "
        f"{stats.orphaned_modules_mib:.1f} MiB.")
  if stats.total_mib >= warn_total_mib:
    warnings.append(f"{stats.name}: total size {stats.total_mib:.1f} MiB "
                    f"(threshold >= {warn_total_mib:.0f} MiB).")
  return warnings


def needs_compaction(
    stats: RepoStats,
    max_packs: int = DEFAULT_MAX_PACKS,
    max_loose_mib: float = DEFAULT_MAX_LOOSE_MIB,
) -> bool:
  """Returns True if the repo should be repacked or pruned."""
  return (stats.core_compression == 0 or stats.pack_count >= max_packs or
          stats.loose_mib >= max_loose_mib or bool(stats.orphaned_modules))


def is_evolution_running(
    markers: Sequence[str] = ACTIVE_PROCESS_MARKERS,) -> bool:
  """Checks whether an evolution process is currently active."""
  proc = subprocess.run(
      ["ps", "-eo", "args"],
      check=False,
      capture_output=True,
      text=True,
  )
  if proc.returncode != 0:
    return False
  own_pid = str(os.getpid())
  for line in proc.stdout.splitlines():
    if own_pid in line or "git_maintenance.py" in line:
      continue
    if any(marker in line for marker in markers):
      return True
  return False


def apply_recommended_config(git_dir: Path) -> None:
  """Applies repo-local compression and repack settings to ``git_dir``."""
  for key, val in RECOMMENDED_GIT_CONFIG.items():
    _git_cmd(git_dir, None, ["config", "--local", key, val])


def compact_repo(
    name: str,
    repo_root: Path,
    git_dir: Path,
    window: int = DEFAULT_REPACK_WINDOW,
    depth: int = DEFAULT_REPACK_DEPTH,
    prune_submodules: bool = True,
) -> Tuple[RepoStats, RepoStats]:
  """Re-enables compression, prunes orphans, and runs a consolidated repack."""
  before = collect_repo_stats(name, repo_root, git_dir)
  apply_recommended_config(git_dir)
  if prune_submodules:
    prune_orphaned_submodules(repo_root, git_dir)
  clean_stale_rebase_head(git_dir)
  logger.info(
      "[%s] Compressing and consolidating %d pack(s) + %d loose object(s) "
      "(%.1f MiB before)...",
      name,
      before.pack_count,
      before.loose_count,
      before.total_mib,
  )
  _git_cmd(
      git_dir,
      repo_root,
      [
          "repack",
          "-a",
          "-d",
          "-f",
          f"--window={window}",
          f"--depth={depth}",
      ],
  )
  _git_cmd(git_dir, repo_root, ["gc", "--prune=now"])
  after = collect_repo_stats(name, repo_root, git_dir)
  saved_mib = before.total_mib - after.total_mib
  logger.info(
      "[%s] Done: %.1f MiB -> %.1f MiB (saved %.1f MiB; packs=%d, loose=%d).",
      name,
      before.total_mib,
      after.total_mib,
      saved_mib,
      after.pack_count,
      after.loose_count,
  )
  return before, after


def collect_top_paths(
    git_dir: Path,
    limit: int = 10,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
  """Computes top on-disk extensions and paths across all git objects."""
  rev_proc = _git_cmd(git_dir, None, ["rev-list", "--objects", "--all"])
  sha_to_path: Dict[str, str] = {}
  for line in rev_proc.stdout.splitlines():
    parts = line.split(" ", 1)
    if len(parts) == 2 and parts[0] not in sha_to_path:
      sha_to_path[parts[0]] = parts[1]

  if not sha_to_path:
    return [], []

  batch_input = "\n".join(sha_to_path.keys()) + "\n"
  cat_proc = subprocess.run(
      [
          "git",
          f"--git-dir={git_dir}",
          "cat-file",
          "--batch-check=%(objecttype) %(objectname) %(objectsize:disk)",
      ],
      input=batch_input,
      check=True,
      capture_output=True,
      text=True,
  )

  ext_bytes: Dict[str, int] = {}
  path_bytes: Dict[str, int] = {}
  for line in cat_proc.stdout.splitlines():
    parts = line.split()
    if len(parts) != 3 or parts[0] != "blob":
      continue
    sha = parts[1]
    try:
      disk_size = int(parts[2])
    except ValueError:
      continue
    rel_path = sha_to_path.get(sha, "")
    if not rel_path:
      continue
    ext = Path(rel_path).suffix.lower() or "(no ext)"
    ext_bytes[ext] = ext_bytes.get(ext, 0) + disk_size
    path_bytes[rel_path] = path_bytes.get(rel_path, 0) + disk_size

  top_exts = sorted(ext_bytes.items(), key=lambda kv: kv[1],
                    reverse=True)[:limit]
  top_paths = sorted(path_bytes.items(), key=lambda kv: kv[1],
                     reverse=True)[:limit]
  return top_exts, top_paths


def create_git_backup(
    repo_root: Path,
    output_dir: Path,
) -> Path:
  """Creates a compressed tar.gz archive of the ``.git`` metadata directory."""
  output_dir.mkdir(parents=True, exist_ok=True)
  stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
  archive_path = output_dir / f"{repo_root.name}_git_backup_{stamp}.tar.gz"
  git_dir = repo_root / DEFAULT_GIT_DIR

  logger.info("Creating git metadata backup archive: %s", archive_path)
  with tarfile.open(archive_path, "w:gz") as tar:
    if git_dir.exists():
      logger.info("  Archiving %s...", git_dir.name)
      tar.add(git_dir, arcname=git_dir.name)

  archive_mib = archive_path.stat().st_size / (1024.0 * 1024.0)
  logger.info("Backup complete: %s (%.1f MiB).", archive_path, archive_mib)
  return archive_path


def cmd_audit(args: argparse.Namespace) -> int:
  """Runs read-only storage health audit on ``.git``."""
  repo_root = Path(args.repo_root).resolve()
  git_dir = repo_root / DEFAULT_GIT_DIR
  if not git_dir.exists():
    logger.error("No .git directory found under %s.", repo_root)
    return 1

  stats = collect_repo_stats("repo (.git)", repo_root, git_dir)
  logger.info(
      "%s: total=%.1f MiB | packs=%d (%.1f MiB) | loose=%d (%.1f MiB) | "
      "orphaned_modules=%.1f MiB | core.compression=%s | pack.window=%s",
      stats.name,
      stats.total_mib,
      stats.pack_count,
      stats.size_pack_mib,
      stats.loose_count,
      stats.loose_mib,
      stats.orphaned_modules_mib,
      stats.core_compression,
      stats.pack_window,
  )
  warnings = evaluate_warnings(
      stats,
      max_packs=args.max_packs,
      max_loose_mib=args.max_loose_mib,
      warn_total_mib=args.warn_mib,
  )
  if args.top_paths > 0:
    top_exts, top_paths = collect_top_paths(git_dir, limit=args.top_paths)
    ext_summary = ", ".join(
        f"{ext}={sz / (1024 * 1024):.1f} MiB" for ext, sz in top_exts)
    logger.info("  Top extensions: %s", ext_summary)
    for rel_path, sz in top_paths:
      logger.info("  Top path: %7.2f MiB  %s", sz / (1024 * 1024), rel_path)

  if warnings:
    for warning in warnings:
      logger.warning("WARN: %s", warning)
    logger.info("Run 'make git-compact' to safely compress and consolidate.")
    return 1 if args.strict else 0

  logger.info("All git storage health checks passed.")
  return 0


def cmd_configure(args: argparse.Namespace) -> int:
  """Applies recommended repo-local git config to ``.git``."""
  repo_root = Path(args.repo_root).resolve()
  git_dir = repo_root / DEFAULT_GIT_DIR
  if not git_dir.exists():
    logger.error("No .git directory found under %s.", repo_root)
    return 1
  apply_recommended_config(git_dir)
  logger.info("Applied recommended repo-local git compression settings.")
  return 0


def cmd_compact(args: argparse.Namespace) -> int:
  """Safely compacts ``.git`` without rewriting history."""
  repo_root = Path(args.repo_root).resolve()
  git_dir = repo_root / DEFAULT_GIT_DIR
  if not git_dir.exists():
    logger.error("No .git directory found under %s.", repo_root)
    return 1

  if not args.force and is_evolution_running():
    logger.error(
        "Active evolution process detected; aborting git-compact to avoid "
        "race conditions. Re-run when idle (or pass --force).")
    return 2

  compact_repo(
      "repo (.git)",
      repo_root,
      git_dir,
      window=args.window,
      depth=args.depth,
      prune_submodules=not args.keep_orphaned_submodules,
  )
  return 0


def cmd_check(args: argparse.Namespace) -> int:
  """Fast threshold check; optionally auto-compacts a fragmented repo."""
  repo_root = Path(args.repo_root).resolve()
  git_dir = repo_root / DEFAULT_GIT_DIR
  if not git_dir.exists():
    return 0

  stats = collect_repo_stats("repo (.git)", repo_root, git_dir)
  if not needs_compaction(
      stats,
      max_packs=args.max_packs,
      max_loose_mib=args.max_loose_mib,
  ):
    logger.info("Git storage healthy (%.1f MiB; no compaction needed).",
                stats.total_mib)
    return 0

  logger.warning(
      "Git maintenance threshold reached (packs=%d, loose=%.1f MiB, "
      "orphaned_modules=%.1f MiB, compression=%s).",
      stats.pack_count,
      stats.loose_mib,
      stats.orphaned_modules_mib,
      stats.core_compression,
  )
  if not args.auto_compact:
    logger.info("Run 'make git-compact' to consolidate packfiles.")
    return 0

  if not args.force and is_evolution_running():
    logger.warning("Skipping auto-compact while evolution is active; run "
                   "'make git-compact' manually once idle.")
    return 0

  compact_repo("repo (.git)", repo_root, git_dir)
  return 0


def cmd_backup(args: argparse.Namespace) -> int:
  """Creates a compressed archive of ``.git`` metadata."""
  repo_root = Path(args.repo_root).resolve()
  out_dir = Path(args.output_dir).expanduser().resolve()
  create_git_backup(repo_root, out_dir)
  return 0


def build_parser() -> argparse.ArgumentParser:
  """Constructs CLI argument parser for git maintenance subcommands."""
  parser = argparse.ArgumentParser(
      description="Git storage audit, compaction, and maintenance helper.")
  parser.add_argument(
      "--repo-root",
      default=str(PROJECT_ROOT),
      help="Path to repository root (defaults to project root).",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_audit = sub.add_parser("audit", help="Read-only git storage audit.")
  p_audit.add_argument("--max-packs", type=int, default=DEFAULT_MAX_PACKS)
  p_audit.add_argument("--max-loose-mib",
                       type=float,
                       default=DEFAULT_MAX_LOOSE_MIB)
  p_audit.add_argument("--warn-mib", type=float, default=DEFAULT_WARN_MIB)
  p_audit.add_argument("--top-paths", type=int, default=0)
  p_audit.add_argument("--strict", action="store_true")
  p_audit.set_defaults(func=cmd_audit)

  p_cfg = sub.add_parser("configure", help="Apply repo-local git settings.")
  p_cfg.set_defaults(func=cmd_configure)

  p_cmp = sub.add_parser("compact", help="Non-destructive deep repack + gc.")
  p_cmp.add_argument("--window", type=int, default=DEFAULT_REPACK_WINDOW)
  p_cmp.add_argument("--depth", type=int, default=DEFAULT_REPACK_DEPTH)
  p_cmp.add_argument("--keep-orphaned-submodules", action="store_true")
  p_cmp.add_argument("--force", action="store_true")
  p_cmp.set_defaults(func=cmd_compact)

  p_chk = sub.add_parser("check", help="Fast threshold check for maintenance.")
  p_chk.add_argument("--max-packs", type=int, default=DEFAULT_MAX_PACKS)
  p_chk.add_argument("--max-loose-mib",
                     type=float,
                     default=DEFAULT_MAX_LOOSE_MIB)
  p_chk.add_argument("--auto-compact", action="store_true")
  p_chk.add_argument("--force", action="store_true")
  p_chk.set_defaults(func=cmd_check)

  p_bkp = sub.add_parser("backup", help="Archive .git metadata.")
  p_bkp.add_argument(
      "--output-dir",
      default=str(PROJECT_ROOT.parent / "mujoco-puppeteer_backups"),
  )
  p_bkp.set_defaults(func=cmd_backup)

  return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
  """CLI entrypoint."""
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - %(levelname)s - %(message)s",
  )
  parser = build_parser()
  args = parser.parse_args(argv)
  return int(args.func(args))


if __name__ == "__main__":
  sys.exit(main())
