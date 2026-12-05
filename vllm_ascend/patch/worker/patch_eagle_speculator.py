# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from importlib.util import find_spec

from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as vllm_speculator_module

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager

vllm_speculator_module.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager

# Newer vLLM moves the consumer into the autoregressive base module. Patch
# that actual owner as well; assigning the old module alone is a no-op there.
if find_spec("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils") is None:
    from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as autoregressive_speculator_module

    autoregressive_speculator_module.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager
