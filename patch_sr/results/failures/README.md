# failures/

该目录由 `patch_sr/verify.py` 在**某个变体未通过门限**时自动写入复现包，
命名为 `<case_id>__<variant_id>/`，每个包含：

* `bundle.pt` — 完整 float64 权威张量（输入、核、标注、掩码）、独立整图参考
  （预测/输入梯度/核梯度/损失）与分片协议结果、变体配置；
* `config.json` — 用例与变体配置、切分分区；
* `measured.json` — 实测误差与判定；
* `REPRODUCE.md` — 复跑命令。

复跑与分阶段诊断：

```sh
/workspace/.venv/bin/python -m patch_sr.reproduce --bundle \
  patch_sr/results/failures/<case_id>__<variant_id>
```

`reproduce` 会重跑原变体、单块基线与同切法 sorted+连续探针，写出 `recheck.json`，
并判断偏差是单块即存在、随分片出现、随顺序/视图布局变化，还是预测对齐之后
才出现在损失或梯度中。

本轮全量 103 个变体全部通过门限，因此本目录没有偏差包。故障保存链路与
诊断分支已用 /tmp 下的演练脚本验证。
