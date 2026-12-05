# SPDX-License-Identifier: Apache-2.0
"""SDK-free checks; subprocesses load a local fake Triton package only."""

import errno
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("amtb_compiler_temp", HERE / "amtb_compiler_temp.py")
repair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repair)


def failing_base(path, error):
    class NativeDirectory:
        __enter__ = tempfile.TemporaryDirectory.__enter__
        __exit__ = tempfile.TemporaryDirectory.__exit__

        def __init__(self, *args, **kwargs):
            self.name = str(path)
            self.calls = 0

        def cleanup(self):
            self.calls += 1
            raise error

    return NativeDirectory


class CompilerCleanupTests(unittest.TestCase):
    def setUp(self):
        self.scope = tempfile.TemporaryDirectory(prefix="cpu_", dir=HERE)
        self.task = Path(self.scope.name)
        self.root = self.task / "job" / "tmp"
        self.root.mkdir(parents=True)
        self.env = {
            "AMTB_NFS_COMPILER_TASK_ROOT": str(self.task),
            "AMTB_NFS_COMPILER_TEMP_DIR": str(self.root),
            "TMPDIR": str(self.root),
        }

    def tearDown(self):
        self.scope.cleanup()

    def instance(self, directory, number=errno.ENOTEMPTY):
        error = OSError(number, "native cleanup failure")
        base = failing_base(directory, error)
        return repair.directory_type(base, self.root)(), error

    def test_exact_task_root_and_environment_reject_before_backend_import(self):
        self.assertEqual(repair.environment_root(self.env), self.root)
        other = self.task / "other"
        other.mkdir()
        invalid = [
            {"TMPDIR": str(self.task)},
            {"AMTB_NFS_COMPILER_TASK_ROOT": str(self.root)},
            {"AMTB_NFS_COMPILER_TASK_ROOT": str(other)},
            {"AMTB_NFS_COMPILER_TEMP_DIR": "relative"},
            {"AMTB_NFS_COMPILER_TEMP_DIR": ""},
        ]
        alias = self.task / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        invalid.append({"AMTB_NFS_COMPILER_TEMP_DIR": str(alias)})
        for changes in invalid:
            with (
                self.subTest(changes=changes),
                self.assertRaises((ValueError, FileNotFoundError)),
            ):
                repair.environment_root({**self.env, **changes})
        missing = dict(self.env)
        del missing["AMTB_NFS_COMPILER_TASK_ROOT"]
        with (
            patch.dict(os.environ, missing, clear=True),
            patch.object(repair.importlib, "import_module") as load,
        ):
            with self.assertRaises(KeyError):
                repair.install_from_environment()
            load.assert_not_called()

    def test_install_is_compiler_local_same_root_only_and_pins_default_dir(self):
        compiler = ModuleType("fake_compiler")
        compiler.tempfile = tempfile
        native = tempfile.TemporaryDirectory
        proxy = repair.install(compiler, self.root)
        self.assertIs(tempfile.TemporaryDirectory, native)
        self.assertIs(proxy.NamedTemporaryFile, tempfile.NamedTemporaryFile)
        self.assertIs(repair.install(compiler, self.root), proxy)
        with proxy.TemporaryDirectory() as name:
            self.assertEqual(Path(name).parent, self.root)
        with self.assertRaises(ValueError):
            repair.install(compiler, self.task)
        with self.assertRaises(ValueError):
            proxy.TemporaryDirectory(dir=self.task)
        compiler.tempfile = object()
        with self.assertRaises(ValueError):
            repair.install(compiler, self.root)

    def test_only_regular_silly_renamed_files_are_deferred(self):
        directory = self.root / "compile"
        directory.mkdir()
        item = directory / ".nfs00000001"
        item.write_bytes(b"still-open-callback")
        instance, _ = self.instance(directory)
        with self.assertLogs(repair.__name__, level="WARNING") as logs:
            instance.cleanup()
        self.assertEqual(instance.calls, 1)
        self.assertEqual(item.read_bytes(), b"still-open-callback")
        self.assertIn(repair.CONTRACT, logs.output[0])

    def test_normal_file_directory_symlink_and_large_residue_rejected(self):
        for kind in ("normal", "directory", "symlink", "too_many"):
            with self.subTest(kind=kind):
                directory = self.root / kind
                directory.mkdir()
                if kind == "normal":
                    (directory / "callback.so").write_text("x")
                elif kind == "directory":
                    (directory / ".nfsdir").mkdir()
                elif kind == "symlink":
                    target = self.task / "target"
                    target.write_text("x")
                    (directory / ".nfslink").symlink_to(target)
                else:
                    for i in range(65):
                        (directory / f".nfs{i}").touch()
                instance, original = self.instance(directory)
                with self.assertRaises(OSError) as caught:
                    instance.cleanup()
                self.assertIs(caught.exception, original)

    def test_outside_equal_root_and_symlink_directory_rejected(self):
        outside = self.task / "outside"
        outside.mkdir()
        (outside / ".nfsfile").touch()
        alias = self.root / "alias"
        alias.symlink_to(outside, target_is_directory=True)
        for path in (outside, self.root, alias):
            with self.subTest(path=path):
                instance, original = self.instance(path)
                with self.assertRaises(OSError) as caught:
                    instance.cleanup()
                self.assertIs(caught.exception, original)

    def test_other_original_cleanup_errors_propagate_unchanged(self):
        for number in (errno.EACCES, errno.EIO, errno.ENOSPC):
            instance, original = self.instance(self.root / "absent", number)
            with self.subTest(number=number), self.assertRaises(OSError) as caught:
                instance.cleanup()
            self.assertIs(caught.exception, original)

    def test_missing_directory_and_bounded_empty_race(self):
        instance, _ = self.instance(self.root / "absent")
        instance.cleanup()
        directory = self.root / "empty"
        directory.mkdir()
        instance, original = self.instance(directory)
        not_empty = OSError(errno.ENOTEMPTY, "empty-race")
        with (
            patch.object(Path, "rmdir", side_effect=[not_empty, None]) as remove,
            patch.object(repair.time, "sleep"),
        ):
            instance.cleanup()
        self.assertEqual(remove.call_count, 2)
        with (
            patch.object(Path, "rmdir", side_effect=not_empty) as remove,
            patch.object(repair.time, "sleep"),
            self.assertRaises(OSError) as caught,
        ):
            instance.cleanup()
        self.assertEqual(remove.call_count, 3)
        self.assertIs(caught.exception, original)
        access = OSError(errno.EACCES, "retry denied")
        with patch.object(Path, "rmdir", side_effect=access), self.assertRaises(OSError) as caught:
            instance.cleanup()
        self.assertIs(caught.exception, access)

    def test_compiler_body_error_survives_allowed_cleanup(self):
        directory = self.root / "compile"
        directory.mkdir()
        (directory / ".nfs0001").touch()
        instance, _ = self.instance(directory)
        compiler_failure = RuntimeError("original compiler failure")
        with self.assertLogs(repair.__name__, level="WARNING"), self.assertRaises(RuntimeError) as caught, instance:
            raise compiler_failure
        self.assertIs(caught.exception, compiler_failure)

    def child_environment(self):
        fake = self.task / "fake"
        package = fake / "triton" / "backends" / "ascend"
        package.mkdir(parents=True)
        for path in (fake / "triton", fake / "triton" / "backends", package):
            (path / "__init__.py").write_text("")
        (package / "compiler.py").write_text("import tempfile\n")
        env = dict(os.environ)
        for key in ("AMTB_NFS_COMPILER_TEMP_DIR", "AMTB_NFS_COMPILER_TASK_ROOT"):
            env.pop(key, None)
        env.update(
            PYTHONPATH=os.pathsep.join((str(HERE), str(fake))),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        return env

    def test_default_startup_does_not_import_backend_and_bad_opt_in_exits(self):
        env = self.child_environment()
        command = [
            sys.executable,
            "-s",
            "-B",
            "-c",
            "import sys; assert 'triton' not in sys.modules; print('default')",
        ]
        process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), "default")
        env.update(self.env)
        env["TMPDIR"] = str(self.task)
        process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 78)
        self.assertNotIn("default", process.stdout)

    def test_explicit_pythonpath_installs_in_real_spawned_python_workers(self):
        env = self.child_environment()
        env.update(self.env)
        launcher = self.task / "spawn_probe.py"
        launcher.write_text("""import json, multiprocessing, os, sys, tempfile
from pathlib import Path
compiler = sys.modules["triton.backends.ascend.compiler"]

def state():
    assert compiler.tempfile is not tempfile
    assert compiler.tempfile._amtb_nfs_cleanup_proxy is True
    assert not any(x in sys.modules for x in ('torch', 'torch_npu', 'vllm'))
    with compiler.tempfile.TemporaryDirectory() as name:
        assert str(Path(name).parent) == os.environ['TMPDIR']
    return {'pid': os.getpid(), 'root': compiler.tempfile.root,
            'compiler': str(Path(compiler.__file__).resolve())}

def worker(queue):
    queue.put(state())

if __name__ == '__main__':
    context = multiprocessing.get_context('spawn')
    queue = context.Queue()
    children = [context.Process(target=worker, args=(queue,)) for _ in range(2)]
    for child in children:
        child.start()
    rows = [state()] + [queue.get(timeout=10) for _ in children]
    for child in children:
        child.join(timeout=10)
        assert child.exitcode == 0
    print(json.dumps(rows))
""")
        process = subprocess.run(
            [sys.executable, "-s", "-B", str(launcher)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        rows = json.loads(process.stdout)
        self.assertEqual(len({row["pid"] for row in rows}), 3)
        self.assertTrue(all(row["root"] == str(self.root) for row in rows))
        self.assertTrue(all(Path(row["compiler"]).is_relative_to(self.task / "fake") for row in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
