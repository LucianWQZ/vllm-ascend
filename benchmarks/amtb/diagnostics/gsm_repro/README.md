# GSM 数值诊断：两个源码范围，一个独立入口

这份小型诊断包用于审阅和重新生成证据，独立于[产品PR #3](https://github.com/LucianWQZ/vllm-ascend/pull/3)。两个诊断源码分支已正常推送并核对远端提交；本文固定代码身份，文档后继提交可以另行更新。它不包含原始日志、PT、完整权重、问题内容或会话历史。执行者提供匹配的运行环境、模型及官方训练集，设备诊断会生成自己的本地文件。

| 范围 | 实测源码及底座 | 已有证据 |
|---|---|---|
| 局部投影对实际行数M的敏感性 | `0652c03d24f79eeb201fc17da1e6f8590e9fc7fc`，底座`9e017bb8daaf9f93385290f653e07920805fff7c` | 同一真实操作数经原bound apply执行，局部A49/A49/B33/B33/A49重复稳定。共同33行有差值，rank0为34个、最大6.103515625e−05；rank1为49个、最大0.000244140625。 |
| 相同N15/C48的native与ON | `aa5c717cba182c90ec53e23f44b9be2dd19224cb`，底座`6d7396b21bc5599fbd28d9d8e518e63e8cc65e4e` | 四阶段完整361个token IDs、text、EOS/finish一致。Target2每rank128个逻辑读取组件、每臂79,626,240字节相同。 |

局部投影的真实链为`RowParallelLinear.forward → AscendUnquantizedLinearMethod.apply → vllm.unquantized_gemm`的PrivateUse1注册实现，再调用`torch.nn.functional.linear`，观测位于原生TP all-reduce之前。没有另写F.linear替代真实调用。相同N两阶段都有预算审计，不能把UNTRACED称为零插桩；Target2快照是观测，不是完整状态恢复重放。

两组具有不同生产底座和资源合同，不能混成同一组开关性能结果。局部M敏感性没有闭合后续Target9首个已提交差异的完整原因；没有完整Target跨形状恢复资格，也没有合格GSM吞吐收益。`VERIFIED_FINDINGS.json`只是已有CPU报告的有界标量摘录，不替代重新执行reader。

## 源码交付范围

本入口包含本文、命令索引、两个CPU reader、源文件SHA清单及两个独立公开源码引用。保留两个checkout；不能把两个底座合成一个engine后继承原测量。

- projection已发布为代码导出提交[`3e297026fccec418fe0b18f5e0f7f340cc6cc9e4`](https://github.com/LucianWQZ/vllm-ascend/tree/3e297026fccec418fe0b18f5e0f7f340cc6cc9e4)，分支为[`diagnostics/gsm-projection-repro-20261207`](https://github.com/LucianWQZ/vllm-ascend/tree/diagnostics/gsm-projection-repro-20261207)。11个新增Python文件与实测0652逐文件字节相同，底座仍是公开v1的9e；已有生产文件没有变化。原服务器示例文档未导出，当前说明用本文替代。3e没有重跑设备，测量身份仍是0652。
- same-budget已在[`diagnostics/gsm-same-budget-20261207`](https://github.com/LucianWQZ/vllm-ascend/tree/diagnostics/gsm-same-budget-20261207)公开，提交就是实测[`aa5c717cba182c90ec53e23f44b9be2dd19224cb`](https://github.com/LucianWQZ/vllm-ascend/tree/aa5c717cba182c90ec53e23f44b9be2dd19224cb)，保留原6d底座和5个新增Python文件。CPU reader严格检查aa5c HEAD和5文件SHA，运行时应固定检出该提交。不能移到最新V2后删除身份检查，继续称原实测已复现。
- 两组的`diagnostic_state.py`、`diagnostic_trace.py`字节相同。共享文件并不消除生产底座差异。公共底座已有的`gsm8k_adapter.py`、`run_columnmap.py`、core补丁和安装指南由相应checkout提供，不重复搬一套运行时。

完整白名单及SHA见`SOURCE_SCOPES.json`。同N reader使用已包含的`same_budget_manifest.json`。本包不包含未设备验证的完整Target恢复开发分支。

公开projection导出源码通过3组CPU测试：共31项，30项通过、1项跳过；11个Python文件的Ruff检查和格式检查均返回0。这些是CPU检查，没有设备重测。跳过项的原始非详细测试摘要没有记录单项原因，不能把它计为通过。公开引用与检查摘要见`PUBLICATION_RECEIPT.json`。本入口的reader和清单可按`PUBLIC_ASSET_ALLOWLIST.json`校验。

把入口包保存在独立目录，再获取两个固定代码checkout。例如，在设置本机`PROJECTION_SOURCE`和`SAME_BUDGET_SOURCE`后执行以下命令；两个目标目录必须尚不存在：

```bash
git clone --branch diagnostics/gsm-projection-repro-20261207 https://github.com/LucianWQZ/vllm-ascend.git "$PROJECTION_SOURCE"
git -C "$PROJECTION_SOURCE" checkout --detach 3e297026fccec418fe0b18f5e0f7f340cc6cc9e4
git clone --branch diagnostics/gsm-same-budget-20261207 https://github.com/LucianWQZ/vllm-ascend.git "$SAME_BUDGET_SOURCE"
git -C "$SAME_BUDGET_SOURCE" checkout --detach aa5c717cba182c90ec53e23f44b9be2dd19224cb
```

projection分支后续可以增加本入口的文档。上述固定代码提交有意保持3e，防止把后续文档提交误写成新的设备实测身份。同预算checkout保持aa5c，不追加文档而改变其reader身份。

## 不需要原服务器数据的运行方法

两个reader默认都不读输入，也不加载Torch或模型。仅检查包入口可运行：

```bash
python3 readers/read_same_n15.py
python3 readers/read_projection_replay.py
```

CPU诊断fixture命令在`COMMAND_INDEX.json`，需相应源码及匹配Python/Torch环境，模型和PT均不需要。CPU fixture通过不代表设备数值证据重新成立。

重新生成设备证据需要A3上合法空闲的TP2/SIO卡组和匹配的Target/Draft资产。已验证环境为Torch2.10.0、torch-npu2.10.0.post7、CANN9.1.0；不要为运行本包盲目升级。使用相应源码的`docs/source/features/tree_speculation.md`与`adaptive_tree_budgets.md`安装匹配core/native扩展。core基准身份为`c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`，同时需要checkout内已声明的伴随补丁；版本字符串本身不能替代这些补丁。

同N范围还需`patches/amtb/vllm-c410-calibration-pool-cap.patch`，该补丁核请求pool不超过任一worker实际可分配容量。其合同是pool2176、maxseq8、外部单请求、context2048、BF16/greedy/eager/同步、无prefix cache、Top64。projection范围的原入口使用maxseq1、context2048及0.85显存比例，没有强制pool2176；不要把两个资源合同互相借用。

给`COMMAND_INDEX.json`中的路径占位符填写本机值：

| 变量 | 本机提供的内容 |
|---|---|
| `PYTHON` | 已正确安装依赖的解释器 |
| `DIAGNOSTIC_PACK` | 本诊断包目录 |
| `PROJECTION_SOURCE`、`SAME_BUDGET_SOURCE` | 两个分别核过源码身份的checkout |
| `TARGET_MODEL`、`DRAFT_MODEL` | 固定版本的Qwen3.8-27B及DFlash2模型目录 |
| `GSM8K_TRAIN_JSONL` | 官方训练集文件 |
| `OUTPUT_ROOT` | 新的本地输出根目录 |
| `TP2_PHYSICAL_PAIR` | 空闲、无预约、拓扑合法的两个物理设备编号 |

训练集完整SHA256必须是`17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`，诊断固定使用索引6145。运行器校验它，不换题。物理设备编号用于可见设备选择，进程内TP rank仍是0/1。

`COMMAND_INDEX.json`给出四个设备命令的完整argv：先native48，再native32的局部投影；另以两个fresh engine运行同N native和ON。各对使用同一卡组顺序运行。命令的子进程环境把对应源码放在Python搜索路径前端，并仅在诊断子进程设置`VLLM_ALLOW_INSECURE_SERIALIZATION=1`，供可信诊断callable RPC使用。不要与正式性能计时并行。

命令索引是可移植执行配方，未在本次打包时重跑模型，也不冒称逐字恢复历史launcher。完成后从真实进程返回码写各自EXIT，例如在一条诊断命令紧接着执行：

```bash
diagnostic_rc=$?
"$PYTHON" -c 'import json,sys; f=open(sys.argv[2],"x"); json.dump({"exit_code":int(sys.argv[1])},f); f.close()' \
  "$diagnostic_rc" "$OUTPUT_ROOT/same-n15/native.EXIT.json"
test "$diagnostic_rc" -eq 0
```

ON及projection用各自输出路径。失败也保存真实退出码，保留失败结果，停止该对验收；不要预填成功。完成实际原生退休、两TP设备drain且没有正式计时后，分别运行CPU reader：

```bash
"$PYTHON" "$DIAGNOSTIC_PACK/readers/read_same_n15.py" \
  --read --source "$SAME_BUDGET_SOURCE" \
  --manifest "$DIAGNOSTIC_PACK/same_budget_manifest.json" \
  --native "$OUTPUT_ROOT/same-n15/native" --on "$OUTPUT_ROOT/same-n15/on" \
  --native-exit "$OUTPUT_ROOT/same-n15/native.EXIT.json" \
  --on-exit "$OUTPUT_ROOT/same-n15/on.EXIT.json" \
  --output "$OUTPUT_ROOT/same-n15/pair.json"

"$PYTHON" "$DIAGNOSTIC_PACK/readers/read_projection_replay.py" \
  --read --source "$PROJECTION_SOURCE" \
  --left "$OUTPUT_ROOT/projection/native48" --right "$OUTPUT_ROOT/projection/native32" \
  --output "$OUTPUT_ROOT/projection/pair.json"
```

捕获后保持本机source/output路径不变直到reader结束：现有reader核实际记录的路径和源码SHA，没有实现任意搬移后重写证据路径。旧服务器的`previous-run`不是必需输入。捕获的完整局部权重、PT与日志只保留在执行者本机，不属于公开诊断包。
