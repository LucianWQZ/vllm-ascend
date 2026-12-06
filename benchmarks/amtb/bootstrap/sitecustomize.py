# SPDX-License-Identifier: Apache-2.0
"""Explicit PYTHONPATH opt-in, inherited by spawned Python workers."""

import os
import sys

if "AMTB_NFS_COMPILER_TEMP_DIR" in os.environ:
    try:
        from amtb_compiler_temp import install_from_environment

        install_from_environment()
    except BaseException as error:
        # Python normally prints and ignores sitecustomize exceptions. An
        # explicitly requested but uninstalled proxy must reject startup.
        print(
            f"AMTB compiler cleanup bootstrap failed: {error!r}",
            file=sys.stderr,
            flush=True,
        )
        os._exit(78)
