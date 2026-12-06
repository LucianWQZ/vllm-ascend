# SPDX-License-Identifier: Apache-2.0
"""Opt-in, compiler-local cleanup of NFS silly-renamed callback libraries.

No global tempfile, SDK file, compiler function, or numerical code is changed.
The caller owns a fresh task TMPDIR; this does not clean it up after a job.
"""

import errno
import importlib
import logging
import os
import stat
import tempfile
import time
from pathlib import Path

CONTRACT = "amtb-compiler-local-nfs-cleanup-v1"
_LOGGER = logging.getLogger(__name__)
_COMPILER = "triton.backends.ascend.compiler"


def _directory(value):
    path = Path(value)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("An absolute, existing directory without a symlink leaf is required")
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError("An existing directory is required")
    return path


def environment_root(environ):
    """Require explicit opt-in, exact TMPDIR, and a strict task-root descendant."""
    root = _directory(environ["AMTB_NFS_COMPILER_TEMP_DIR"])
    task = _directory(environ["AMTB_NFS_COMPILER_TASK_ROOT"])
    tmpdir = _directory(environ["TMPDIR"])
    if root != tmpdir or root == task or not root.is_relative_to(task):
        raise ValueError("Compiler TMPDIR must be an exact, strict task-root descendant")
    return root


def directory_type(base, root):
    """Retain native allocation/cleanup; defer only the narrow ENOTEMPTY case."""
    root = _directory(root)

    class NFSTemporaryDirectory(base):
        def __init__(self, *args, **kwargs):
            # Pin only this compiler's directory, even if global gettempdir()
            # was cached before the opt-in. Explicit foreign dirs fail closed.
            if len(args) >= 3:
                declared = args[2]
                args = (*args[:2], str(root), *args[3:])
            else:
                declared = kwargs.get("dir")
                kwargs["dir"] = str(root)
            if declared is not None and _directory(declared) != root:
                raise ValueError("Compiler TemporaryDirectory belongs to another root")
            super().__init__(*args, **kwargs)

        def cleanup(self):
            try:
                return super().cleanup()
            except OSError as original:
                if original.errno != errno.ENOTEMPTY:
                    raise
                path = Path(self.name)
                resolved = path.resolve()
                if path.is_symlink() or resolved == root or not resolved.is_relative_to(root):
                    raise
                for attempt in range(3):
                    try:
                        remaining = list(path.iterdir())
                    except FileNotFoundError:
                        return None
                    if remaining:
                        if len(remaining) > 64 or any(not p.name.startswith(".nfs") for p in remaining):
                            raise original
                        try:
                            regular = all(stat.S_ISREG(p.lstat().st_mode) for p in remaining)
                        except FileNotFoundError:
                            # A disappearing silly-renamed file gets the same
                            # bounded metadata retry as an empty-dir race.
                            regular = None
                        if regular is False:
                            raise original
                        if regular is True:
                            _LOGGER.warning(
                                "%s: deferred open NFS callback cleanup pid=%s directory=%s names=%s",
                                CONTRACT,
                                os.getpid(),
                                path,
                                sorted(p.name for p in remaining),
                            )
                            return None
                    else:
                        try:
                            path.rmdir()
                            return None
                        except FileNotFoundError:
                            return None
                        except OSError as retry:
                            if retry.errno != errno.ENOTEMPTY:
                                raise
                    if attempt < 2:
                        time.sleep(0.01)
                raise original

    return NFSTemporaryDirectory


class CompilerTempfileProxy:
    """Delegate every attribute except this compiler's TemporaryDirectory."""

    _amtb_nfs_cleanup_proxy = True

    def __init__(self, original, root):
        self._original = original
        self.root = str(root)
        self.TemporaryDirectory = directory_type(original.TemporaryDirectory, root)

    def __getattr__(self, name):
        return getattr(self._original, name)


def install(compiler, root):
    root = _directory(root)
    current = compiler.tempfile
    if isinstance(current, CompilerTempfileProxy):
        if current.root != str(root):
            raise ValueError("Compiler cleanup proxy belongs to another task root")
        return current
    if current is not tempfile:
        raise ValueError("Compiler tempfile reference was already replaced")
    proxy = CompilerTempfileProxy(current, root)
    compiler.tempfile = proxy
    return proxy


def install_from_environment():
    # Validate before importing the real backend. Tests use a fake compiler;
    # this module itself imports no SDK and performs no backend import.
    root = environment_root(os.environ)
    compiler = importlib.import_module(_COMPILER)
    return install(compiler, root)
