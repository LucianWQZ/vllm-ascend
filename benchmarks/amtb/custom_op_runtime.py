# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the complete pinned operator package before importing torch."""

import os
import sys
from pathlib import Path

_PREPARED_VENDOR = None


def prepare_custom_op_environment():
    global _PREPARED_VENDOR
    torch_loaded = "torch" in sys.modules or "torch_npu" in sys.modules
    if _PREPARED_VENDOR is not None:
        entries = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")
        if not entries or entries[0] != _PREPARED_VENDOR:
            raise RuntimeError("Custom OPP registration changed after its early binding")
        return dict(vendor=_PREPARED_VENDOR, prepared_before_torch=True, reused=True)
    if torch_loaded:
        raise RuntimeError("Start this benchmark before importing torch or torch_npu")
    # This import contains only argparse, JSON and path helpers. Its complete
    # package check also verifies the referenced SoC kernel binaries.
    from run_nodes import check_custom_op_package

    vendor = check_custom_op_package()
    api = Path(vendor) / "op_api/lib"
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)
    os.environ["LD_LIBRARY_PATH"] = str(api) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    _PREPARED_VENDOR = str(vendor)
    receipt = dict(vendor=str(vendor), prepared_before_torch=True, reused=False)
    print("AMTB custom OPP binding: " + str(vendor), flush=True)
    return receipt
