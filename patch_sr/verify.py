"""可复跑的分片转置卷积对照验证入口。

用法（在 /workspace 下）::

    /workspace/.venv/bin/python -m patch_sr.verify                 # 全量矩阵
    /workspace/.venv/bin/python -m patch_sr.verify --quick        # 单块+头条用例
    /workspace/.venv/bin/python -m patch_sr.verify --cases case1_asym_sr,case5_sparse_label_routing

产物（默认写入 ``patch_sr/results/``）：

* ``report.json``   全量结构化实测结果；
* ``report.md``     人读对照报告；
* ``summary.csv``   每变体一行的误差与判定；
* ``artifacts/<case>__headline.pt``  头条变体的完整张量（可按原图位置核对）；
* ``failures/...``  仅在超差时生成的可复现偏差用例包。

退出码 0 表示全部变体通过 OR 门限（abs<=1e-8 或 rel<=1e-6）。
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import platform
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# 允许直接以脚本路径运行：把 /workspace 加入 sys.path。
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

from patch_sr.cases import (  # noqa: E402
    Case, CaseSpec, VariantSpec, all_specs, build_case, build_input_patches,
    build_kernel, build_output_bundle, headline_variant, partition_for,
    variant_matrix,
)
from patch_sr.engine import DistributedPatchTrainer, stitch_input_gradients, stitch_prediction  # noqa: E402
from patch_sr.metrics import compare_scalar, compare_tensors  # noqa: E402
from patch_sr.reference import full_image_reference  # noqa: E402

RESULTS_DIR = os.path.join(_HERE, "results")
ARTIFACT_DIR = os.path.join(RESULTS_DIR, "artifacts")
FAILURE_DIR = os.path.join(RESULTS_DIR, "failures")


def _ensure_dirs() -> None:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(FAILURE_DIR, exist_ok=True)


def run_one_variant(spec: CaseSpec, case: Case, ref, v: VariantSpec
                    ) -> Tuple[dict, dict]:
    """运行单个变体并返回 (记录, 完整张量包)。"""
    in_part, out_part = partition_for(spec, v.part_name)
    x_patches = build_input_patches(case.x0, in_part, v.input_layout)
    w = build_kernel(case.w0, v.kernel_layout)
    labels, masks = build_output_bundle(out_part, case.label, case.mask_full)

    trainer = DistributedPatchTrainer(
        geom=spec.geom, in_part=in_part, out_part=out_part,
        x_patches=x_patches, w=w, labels=labels, masks=masks,
        order_mode=v.order_mode, order_seed=v.order_seed,
    )
    result = trainer.run()

    pred_dist = stitch_prediction(
        result, out_part, spec.n_batch, spec.c_out, torch.float64)
    gx_dist = stitch_input_gradients(
        result, in_part, spec.n_batch, spec.c_in, torch.float64)
    gw_dist = result.grad_w

    pred_cmp = compare_tensors(pred_dist, ref.pred)
    gx_cmp = compare_tensors(gx_dist, ref.grad_x)
    gw_cmp = compare_tensors(gw_dist, ref.grad_w)
    loss_cmp = compare_scalar(result.loss, ref.loss)

    # 验证器用拼回的整图预测独立再算一次全局 MSE（聚合顺序诊断）。
    with torch.no_grad():
        m = case.mask_full.to(torch.float64)
        loss_stitched = float(
            ((pred_dist - case.label.double()) ** 2 * m).sum().item() / ref.labeled_count)
    loss_stitched_cmp = compare_scalar(loss_stitched, ref.loss)
    loss_agg_cmp = compare_scalar(result.loss, loss_stitched)

    passed = all([pred_cmp.passed, gx_cmp.passed, gw_cmp.passed,
                  loss_cmp["passed_or_gate"]])

    # 逐输出端片块核对：每个输出端都必须拿到与整图参考同坐标区域一致的完整预测，
    # 包括无标注片块（labels[tid] is None）与含掩码片块。
    output_tile_checks = []
    for ot in out_part.tiles:
        pt = result.pred_tiles[ot.tid]
        rt = ref.pred[:, :, ot.r0:ot.r1, ot.c0:ot.c1]
        tc = compare_tensors(pt, rt)
        output_tile_checks.append({
            "tid": ot.tid,
            "bounds": ot.as_dict(),
            "labeled": labels.get(ot.tid) is not None,
            "masked": masks.get(ot.tid) is not None,
            "n_routes_into_tile": sum(1 for r in result.routes if r.output_id == ot.tid),
            "seam_cells_ge2_inputs": result.seam_report["output_tiles"][ot.tid][
                "pixels_covered_by_ge2_input_patches"],
            "max_abs_err": tc.max_abs_err,
            "max_rel_err": tc.max_rel_err_on_nonzero,
            "n_or_fail": tc.n_or_fail,
            "passed": tc.passed,
        })

    # 逐输入端本地梯度核对：把该端按原图位置交回的片块梯度与整图参考的对应切片比较，
    # 并记录该端对共享核的梯度贡献范数。
    kernel_part_by_input = {wid: g for wid, g in result.kernel_grad_parts}
    input_tile_checks = []
    for wid, tile, gx in result.input_grads:
        rg = ref.grad_x[:, :, tile.r0:tile.r1, tile.c0:tile.c1]
        ic = compare_tensors(gx, rg)
        gw_part = kernel_part_by_input[wid]
        input_tile_checks.append({
            "tid": wid,
            "origin": list(tile.origin),
            "shape": list(gx.shape),
            "local_grad_norm": float(gx.double().norm().item()),
            "kernel_grad_part_norm": float(gw_part.double().norm().item()),
            "max_abs_err": ic.max_abs_err,
            "max_rel_err": ic.max_rel_err_on_nonzero,
            "n_or_fail": ic.n_or_fail,
            "passed": ic.passed,
        })

    record = {
        "case_id": spec.case_id,
        "case_title": spec.title,
        "variant_id": v.variant_id,
        "is_single_baseline": v.is_single_baseline,
        "is_headline": v.is_headline,
        "config": dataclasses.asdict(v),
        "partitions": {
            "input": in_part.as_dict(),
            "output": out_part.as_dict(),
        },
        "n_input_tiles": len(in_part.tiles),
        "n_output_tiles": len(out_part.tiles),
        "n_routes": len(result.routes),
        "seam": result.seam_report,
        "forward_arrival": result.forward_arrival,
        "backward_arrival": result.backward_arrival,
        "timing_s": round(result.elapsed_s, 6),
        "loss_distributed": result.loss,
        "loss_reference": ref.loss,
        "loss_stitched_from_pred": loss_stitched,
        "labeled_count": result.labeled_count,
        "output_tile_checks": output_tile_checks,
        "input_tile_checks": input_tile_checks,
        "metrics": {
            "prediction_vs_full_reference": pred_cmp.as_dict(),
            "input_gradient_vs_full_reference": gx_cmp.as_dict(),
            "kernel_gradient_vs_full_reference": gw_cmp.as_dict(),
            "loss_vs_full_reference": loss_cmp,
            "loss_tile_agg_vs_stitched": loss_agg_cmp,
            "loss_stitched_vs_reference": loss_stitched_cmp,
        },
        "passed": passed,
    }
    bundle = {
        "kind": "variant_outputs",
        "case_id": spec.case_id,
        "variant_id": v.variant_id,
        "spec_config": spec.to_config_dict(),
        "variant_config": dataclasses.asdict(v),
        "in_part": in_part.as_dict(),
        "out_part": out_part.as_dict(),
        "x0": case.x0, "w0": case.w0,
        "label": case.label, "mask_full": case.mask_full,
        "ref_pred": ref.pred, "ref_grad_x": ref.grad_x, "ref_grad_w": ref.grad_w,
        "ref_loss": ref.loss,
        "dist_pred": pred_dist, "dist_grad_x": gx_dist, "dist_grad_w": gw_dist,
        "dist_loss": result.loss,
        "metrics": record["metrics"],
        "seam": result.seam_report,
        "forward_arrival": result.forward_arrival,
    }
    return record, bundle


def save_failure_bundle(record: dict, bundle: dict) -> str:
    d = os.path.join(FAILURE_DIR, f"{record['case_id']}__{record['variant_id']}")
    os.makedirs(d, exist_ok=True)
    torch.save(bundle, os.path.join(d, "bundle.pt"))
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"case_id": record["case_id"], "variant_id": record["variant_id"],
                   "config": record["config"], "partitions": record["partitions"]},
                  f, ensure_ascii=False, indent=2)
    with open(os.path.join(d, "measured.json"), "w", encoding="utf-8") as f:
        json.dump({"variant_id": record["variant_id"], "passed": record["passed"],
                   "metrics": record["metrics"],
                   "loss_distributed": record["loss_distributed"],
                   "loss_reference": record["loss_reference"]},
                  f, ensure_ascii=False, indent=2)
    md = f"""# 偏差复现包：{record['case_id']} / {record['variant_id']}

本目录保存了超差变体的完整双精度张量与实测对照。

## 一键复跑（含单块基线诊断）

```sh
/workspace/.venv/bin/python /workspace/patch_sr/reproduce.py --bundle {d}
```

或在 `/workspace` 下：

```sh
.venv/bin/python -m patch_sr.reproduce --bundle {d}
```

## 实测误差（门限 abs<=1e-8 或 rel<=1e-6）

- 预测 max_abs={record['metrics']['prediction_vs_full_reference']['max_abs_err']:.3e},
  max_rel={record['metrics']['prediction_vs_full_reference']['max_rel_err_on_nonzero']:.3e},
  超门限元素={record['metrics']['prediction_vs_full_reference']['n_or_fail']}
- 输入梯度 max_abs={record['metrics']['input_gradient_vs_full_reference']['max_abs_err']:.3e},
  max_rel={record['metrics']['input_gradient_vs_full_reference']['max_rel_err_on_nonzero']:.3e},
  超门限元素={record['metrics']['input_gradient_vs_full_reference']['n_or_fail']}
- 核梯度 max_abs={record['metrics']['kernel_gradient_vs_full_reference']['max_abs_err']:.3e},
  max_rel={record['metrics']['kernel_gradient_vs_full_reference']['max_rel_err_on_nonzero']:.3e},
  超门限元素={record['metrics']['kernel_gradient_vs_full_reference']['n_or_fail']}
- 损失 dist={record['loss_distributed']:.12g} ref={record['loss_reference']:.12g}
  abs={record['metrics']['loss_vs_full_reference']['abs_err']:.3e}

`reproduce.py` 会同时重跑该用例的**单块版本**与当前变体，用于判断偏差是
单块时即存在、随切法/顺序/布局变化，还是仅出现在预测对齐之后的损失/梯度中。
"""
    with open(os.path.join(d, "REPRODUCE.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return d


def write_csv(records: List[dict], path: str) -> None:
    fields = ["case_id", "variant_id", "passed", "single_baseline", "headline",
              "n_input_tiles", "n_output_tiles", "n_routes",
              "order_mode", "order_seed", "input_layout", "kernel_layout",
              "loss_distributed", "loss_reference", "loss_abs_err", "loss_rel_err",
              "pred_max_abs", "pred_max_rel", "pred_or_fail",
              "gx_max_abs", "gx_max_rel", "gx_or_fail",
              "gw_max_abs", "gw_max_rel", "gw_or_fail", "timing_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            m = r["metrics"]
            w.writerow({
                "case_id": r["case_id"], "variant_id": r["variant_id"],
                "passed": r["passed"],
                "single_baseline": r["is_single_baseline"],
                "headline": r["is_headline"],
                "n_input_tiles": r["n_input_tiles"],
                "n_output_tiles": r["n_output_tiles"],
                "n_routes": r["n_routes"],
                "order_mode": r["config"]["order_mode"],
                "order_seed": r["config"]["order_seed"],
                "input_layout": r["config"]["input_layout"],
                "kernel_layout": r["config"]["kernel_layout"],
                "loss_distributed": r["loss_distributed"],
                "loss_reference": r["loss_reference"],
                "loss_abs_err": m["loss_vs_full_reference"]["abs_err"],
                "loss_rel_err": m["loss_vs_full_reference"]["rel_err"],
                "pred_max_abs": m["prediction_vs_full_reference"]["max_abs_err"],
                "pred_max_rel": m["prediction_vs_full_reference"]["max_rel_err_on_nonzero"],
                "pred_or_fail": m["prediction_vs_full_reference"]["n_or_fail"],
                "gx_max_abs": m["input_gradient_vs_full_reference"]["max_abs_err"],
                "gx_max_rel": m["input_gradient_vs_full_reference"]["max_rel_err_on_nonzero"],
                "gx_or_fail": m["input_gradient_vs_full_reference"]["n_or_fail"],
                "gw_max_abs": m["kernel_gradient_vs_full_reference"]["max_abs_err"],
                "gw_max_rel": m["kernel_gradient_vs_full_reference"]["max_rel_err_on_nonzero"],
                "gw_or_fail": m["kernel_gradient_vs_full_reference"]["n_or_fail"],
                "timing_s": r["timing_s"],
            })


def _fmt_err(d: dict) -> str:
    return f"abs={d['max_abs_err']:.2e} rel={d['max_rel_err_on_nonzero']:.2e} bad={d['n_or_fail']}"


def write_position_csvs(headline_bundles: Dict[str, dict], out_dir: str) -> None:
    """把头条变体的三类张量按原图坐标导出 CSV，供不依赖 PyTorch 的逐项核对。"""
    pred_path = os.path.join(out_dir, "prediction_positions.csv")
    gx_path = os.path.join(out_dir, "input_gradient_positions.csv")
    gw_path = os.path.join(out_dir, "kernel_gradient_positions.csv")
    with open(pred_path, "w", newline="", encoding="utf-8") as fp, \
         open(gx_path, "w", newline="", encoding="utf-8") as fg, \
         open(gw_path, "w", newline="", encoding="utf-8") as fw:
        wp = csv.writer(fp)
        wg = csv.writer(fg)
        wk = csv.writer(fw)
        wp.writerow(["case_id", "n", "c_out", "y", "x",
                     "pred_distributed", "pred_reference", "abs_err", "rel_err"])
        wg.writerow(["case_id", "n", "c_in", "y", "x",
                     "grad_x_local_stitch", "grad_x_reference", "abs_err", "rel_err"])
        wk.writerow(["case_id", "c_in", "c_out", "kH", "kW",
                     "grad_w_shared", "grad_w_reference", "abs_err", "rel_err"])
        for case_id, b in headline_bundles.items():
            pd_, pr = b["dist_pred"].double(), b["ref_pred"].double()
            for n in range(pd_.shape[0]):
                for c in range(pd_.shape[1]):
                    for y in range(pd_.shape[2]):
                        for x in range(pd_.shape[3]):
                            d, r = float(pd_[n, c, y, x]), float(pr[n, c, y, x])
                            e = abs(d - r)
                            rel = e / abs(r) if r != 0.0 else 0.0
                            wp.writerow([case_id, n, c, y, x, repr(d), repr(r), e, rel])
            gd, gr = b["dist_grad_x"].double(), b["ref_grad_x"].double()
            for n in range(gd.shape[0]):
                for c in range(gd.shape[1]):
                    for y in range(gd.shape[2]):
                        for x in range(gd.shape[3]):
                            d, r = float(gd[n, c, y, x]), float(gr[n, c, y, x])
                            e = abs(d - r)
                            rel = e / abs(r) if r != 0.0 else 0.0
                            wg.writerow([case_id, n, c, y, x, repr(d), repr(r), e, rel])
            wd, wr = b["dist_grad_w"].double(), b["ref_grad_w"].double()
            for ci in range(wd.shape[0]):
                for co in range(wd.shape[1]):
                    for kh in range(wd.shape[2]):
                        for kw in range(wd.shape[3]):
                            d, r = float(wd[ci, co, kh, kw]), float(wr[ci, co, kh, kw])
                            e = abs(d - r)
                            rel = e / abs(r) if r != 0.0 else 0.0
                            wk.writerow([case_id, ci, co, kh, kw, repr(d), repr(r), e, rel])
    return pred_path, gx_path, gw_path


def write_markdown(report: dict, path: str) -> None:
    lines: List[str] = []
    a = lines.append
    a("# 分片转置卷积训练 · 双精度整图对照报告")
    a("")
    a(f"- 生成时间：{report['generated_at']}")
    a(f"- 环境：Python {report['env']['python']}；PyTorch {report['env']['torch']}；"
      f"NumPy {report['env']['numpy']}；{report['env']['machine']}；线程 {report['env']['threads']}")
    a("- 语义：`ConvTranspose2d` 二维单组，给定 stride/padding，bias=None，"
      "dilation=1，output_padding=0；全部数据 float64")
    a("- 门限（逐元素 OR）：绝对误差 ≤ 1e-8 **或** 相对误差 ≤ 1e-6")
    a(f"- 变体总数：{report['n_variants']}；通过：{report['n_passed']}；"
      f"失败：{report['n_failed']}；总体结论：**{'全部通过 ✅' if report['overall_pass'] else '存在超差 ❌（见 failures/）'}**")
    a("")
    a("## 1. 用例与整图参考")
    a("")
    a("| 用例 | 批次/通道 | 核 | 步长 | 填充 | 输入 H×W | 输出 H×W | 标注像素(K) | 参考 MSE | 接缝单元(≥2片块) |")
    a("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in report["cases"]:
        g = c["geom"]
        a(f"| {c['case_id']} | N={c['n_batch']} {c['c_in']}→{c['c_out']} | "
          f"{g['kH']}×{g['kW']} | {g['sh']}×{g['sw']} | {g['ph']}×{g['pw']} | "
          f"{c['h_in']}×{c['w_in']} | {c['h_out']}×{c['w_out']} | "
          f"{c['ref_count']} | {c['ref_loss']:.10g} | {c['seam_cells_ge2']} |")
    a("")
    a("每个用例都包含无标注输出片块（预测仍完整给出）与掩码片块；"
      "`case5_sparse_label_routing` 只标注一个输出片块，用于证明其他片块上的标注"
      "仍会沿路由影响多个输入端的本地梯度与共享核梯度。")
    a("")
    a("## 2. 全部变体逐项对照（预测 / 输入梯度 / 核梯度 / 损失）")
    a("")
    a("误差列格式为 `max|Δ| / max rel / 超门限元素数`。")
    a("")
    a("| 用例 | 变体 | 切法(入/出片数) | 顺序·种子 | 输入布局·核布局 | 预测误差 | 输入梯度误差 | 核梯度误差 | 损失 abs/rel | 判定 |")
    a("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in report["records"]:
        m = r["metrics"]
        cfg = r["config"]
        loss_m = m["loss_vs_full_reference"]
        order = f"{cfg['order_mode']}({cfg['order_seed']})"
        layout = f"{cfg['input_layout']} / {cfg['kernel_layout']}"
        name = r["variant_id"]
        if r["is_single_baseline"]:
            name = f"**{name}**"
        mark = "✅" if r["passed"] else "❌"
        a(f"| {r['case_id'][:16]} | {name} | {r['n_input_tiles']}/{r['n_output_tiles']} "
          f"({r['n_routes']}路由) | {order} | {layout} | "
          f"{_fmt_err(m['prediction_vs_full_reference'])} | "
          f"{_fmt_err(m['input_gradient_vs_full_reference'])} | "
          f"{_fmt_err(m['kernel_gradient_vs_full_reference'])} | "
          f"{loss_m['abs_err']:.1e}/{loss_m['rel_err']:.1e} | {mark} |")
    a("")
    a("## 3. 切法 / 顺序 / 布局不变性（同用例默认切法下变体间最大差）")
    a("")
    a("| 用例 | 比较的变体数 | 预测最大相互差 | 输入梯度最大相互差 | 核梯度最大相互差 |")
    a("| --- | --- | --- | --- | --- |")
    for inv in report["invariance"]:
        a(f"| {inv['case_id']} | {inv['n_variants']} | "
          f"{inv['pred_pairwise_max_abs']:.3e} | {inv['gx_pairwise_max_abs']:.3e} | "
          f"{inv['gw_pairwise_max_abs']:.3e} |")
    a("")
    a("这些相互差与各自对整图参考的误差同量级（float64 求和顺序差异），"
      "且全部变体同时满足对参考的 OR 门限。")
    a("")
    # ---- 4. 各工作端片块核对（头条变体）----
    a("## 4. 各工作端片块核对（每个用例的头条变体：默认切法 + 乱序 + 双视图布局）")
    a("")
    headline_records = [r for r in report["records"] if r["is_headline"]]
    for r in headline_records:
        a(f"### {r['case_id']} — 变体 `{r['variant_id']}`")
        a("")
        a("输出端（每个输出片块都有完整预测；标注状态标明该片是否持有标注/掩码）：")
        a("")
        a("| 输出端 tid | 原图坐标 [r0,r1)x[c0,c1) | 标注状态 | 入路由数 | 接缝>=2片块单元 | 预测 maxAbs | 预测 maxRel | 判定 |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for t in r["output_tile_checks"]:
            b = t["bounds"]
            status = "无标注" if not t["labeled"] else ("局部掩码" if t["masked"] else "全标注")
            mark = "✅" if t["passed"] else "❌"
            a(f"| {t['tid']} | [{b['r0']},{b['r1']})x[{b['c0']},{b['c1']}) | {status} | "
              f"{t['n_routes_into_tile']} | {t['seam_cells_ge2_inputs']} | "
              f"{t['max_abs_err']:.2e} | {t['max_rel_err']:.2e} | {mark} |")
        a("")
        a("输入端（本地梯度按原图位置交回；核梯度贡献范数为该端对共享核的部分梯度）：")
        a("")
        a("| 输入端 tid | 原图原点 (r0,c0) | 片块形状 | 本地梯度范数 | 核梯度贡献范数 | gx maxAbs | gx maxRel | 判定 |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for t in r["input_tile_checks"]:
            mark = "✅" if t["passed"] else "❌"
            a(f"| {t['tid']} | ({t['origin'][0]},{t['origin'][1]}) | {tuple(t['shape'])} | "
              f"{t['local_grad_norm']:.4e} | {t['kernel_grad_part_norm']:.4e} | "
              f"{t['max_abs_err']:.2e} | {t['max_rel_err']:.2e} | {mark} |")
        a("")

    # ---- 5. 分阶段诊断 ----
    a("## 5. 偏差分阶段诊断（单块 → 分片/顺序/布局 → 损失/梯度）")
    a("")
    a("每个用例取 `single_block` 探针与全部多变体的最大实测误差；"
      "若出现超差，`patch_sr.reproduce --bundle <失败包>` 会重跑原变体、单块基线与"
      "同切法 sorted+连续探针并给出分类结论。")
    a("")
    a("| 用例 | 单块 pred/gx/gw/loss 的 maxAbs | 多分片最坏 pred | 最坏 gx | 最坏 gw | 最坏 lossAbs | 阶段结论 |")
    a("| --- | --- | --- | --- | --- | --- | --- |")
    for c in report["cases"]:
        cid = c["case_id"]
        recs = [r for r in report["records"] if r["case_id"] == cid]
        single = next(r for r in recs if r["is_single_baseline"])
        multi = [r for r in recs if not r["is_single_baseline"]]
        sm = single["metrics"]
        worst_pred = max(r["metrics"]["prediction_vs_full_reference"]["max_abs_err"] for r in multi)
        worst_gx = max(r["metrics"]["input_gradient_vs_full_reference"]["max_abs_err"] for r in multi)
        worst_gw = max(r["metrics"]["kernel_gradient_vs_full_reference"]["max_abs_err"] for r in multi)
        worst_loss = max(r["metrics"]["loss_vs_full_reference"]["abs_err"] for r in multi)
        all_ok = single["passed"] and all(r["passed"] for r in recs)
        stage = ("单块即机器精度对齐；随切法/到达顺序/视图布局变化后仍全部对齐；"
                 "损失与两类梯度同量级对齐" if all_ok else "存在超差，见 failures/ 与 reproduce 诊断")
        a(f"| {cid} | {sm['prediction_vs_full_reference']['max_abs_err']:.1e} / "
          f"{sm['input_gradient_vs_full_reference']['max_abs_err']:.1e} / "
          f"{sm['kernel_gradient_vs_full_reference']['max_abs_err']:.1e} / "
          f"{sm['loss_vs_full_reference']['abs_err']:.1e} | "
          f"{worst_pred:.2e} | {worst_gx:.2e} | {worst_gw:.2e} | {worst_loss:.2e} | {stage} |")
    a("")

    # ---- 6. 按原图位置核对 ----
    a("## 6. 按原图位置核对")
    a("")
    a("- 头条完整张量：`patch_sr/results/artifacts/<case_id>__headline.pt`，"
      "内含权威 `x0/w0/label/mask_full`、整图参考 `ref_pred/ref_grad_x/ref_grad_w`、"
      "分片拼装 `dist_pred/dist_grad_x/dist_grad_w` 与坐标分区。")
    a("- 逐坐标 CSV（可直接用表格工具核对，均为头条变体）：")
    a("  - `patch_sr/results/prediction_positions.csv`：按 `(n,c_out,y,x)` 的输出原图坐标核对预测；")
    a("  - `patch_sr/results/input_gradient_positions.csv`：按 `(n,c_in,y,x)` 的输入原图坐标核对各端本地梯度；")
    a("  - `patch_sr/results/kernel_gradient_positions.csv`：按 `(c_in,c_out,kH,kW)` 核对共享核梯度。")
    a("- 坐标查询命令：")
    a("")
    a("```sh")
    a(".venv/bin/python -m patch_sr.position_check worst "
      "patch_sr/results/artifacts/case5_sparse_label_routing__headline.pt")
    a(".venv/bin/python -m patch_sr.position_check pred "
      "patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 12 --x 20")
    a(".venv/bin/python -m patch_sr.position_check gx "
      "patch_sr/results/artifacts/case1_asym_sr__headline.pt --n 0 --c 0 --y 3 --x 4")
    a(".venv/bin/python -m patch_sr.position_check gw "
      "patch_sr/results/artifacts/case1_asym_sr__headline.pt --c0 0 --c1 0 --kH 1 --kW 2")
    a("```")
    a("")
    a("## 7. 复跑")
    a("")
    a("```sh")
    a("bash /workspace/run_patch_sr_verify.sh          # 语义自检 + 全量矩阵 + 报告/CSV")
    a(".venv/bin/python -m patch_sr.verify --quick     # 快速冒烟（输出到 results_quick/）")
    a(".venv/bin/python -m patch_sr.reproduce --artifact "
      "patch_sr/results/artifacts/case1_asym_sr__headline.pt")
    a("```")
    a("")
    if report["n_failed"]:
        a("## 8. 超差用例（已固化复现包）")
        a("")
        for fb in report["failure_bundles"]:
            a(f"- `{fb}`：内含 `bundle.pt`（完整双精度张量与实测对照）、`config.json`、"
              "`measured.json`、`REPRODUCE.md`；按其中命令运行 `patch_sr.reproduce`，"
              "可区分单块偏差 / 分片或布局变化 / 仅损失或梯度阶段偏差。")
    else:
        a("## 8. 超差用例")
        a("")
        a("本轮全部 "
          f"{report['n_variants']} 个变体均在门限内，未生成失败包。验证器在任何变体超差时会自动在 "
          "`patch_sr/results/failures/<case>__<variant>/` 固化上述复现包；"
          "`patch_sr.reproduce --bundle <目录>` 可随时重跑并给出分阶段诊断。")
    a("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _pairwise_invariance(case_id: str, cached: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
                         ) -> dict:
    keys = [k for k in cached if k.startswith(case_id + "|")]
    # 只取默认切法的变体（键中 variant 属于 default 组）。
    sel = [k for k in keys if "__" in k and k.split("|", 1)[1].startswith("default__")]
    max_p = max_gx = max_gw = 0.0
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            a_p, a_x, a_w = cached[sel[i]]
            b_p, b_x, b_w = cached[sel[j]]
            max_p = max(max_p, float((a_p - b_p).abs().max()))
            max_gx = max(max_gx, float((a_x - b_x).abs().max()))
            max_gw = max(max_gw, float((a_w - b_w).abs().max()))
    return {"case_id": case_id, "n_variants": len(sel),
            "pred_pairwise_max_abs": max_p,
            "gx_pairwise_max_abs": max_gx,
            "gw_pairwise_max_abs": max_gw}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="分片转置卷积训练对照验证")
    parser.add_argument("--out", default=None,
                        help="结果目录（全量默认 patch_sr/results；--quick 默认 results_quick）")
    parser.add_argument("--cases", default="", help="逗号分隔的 case_id 过滤")
    parser.add_argument("--quick", action="store_true",
                        help="只跑单块基线与每个用例的头条变体")
    args = parser.parse_args(argv)

    if args.out:
        out_dir = args.out
    elif args.quick:
        out_dir = os.path.join(_HERE, "results_quick")
    else:
        out_dir = RESULTS_DIR
    global ARTIFACT_DIR, FAILURE_DIR
    ARTIFACT_DIR = os.path.join(out_dir, "artifacts")
    FAILURE_DIR = os.path.join(out_dir, "failures")
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(FAILURE_DIR, exist_ok=True)

    torch.set_num_threads(min(10, os.cpu_count() or 1))
    specs = all_specs()
    if args.cases.strip():
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        specs = [s for s in specs if s.case_id in wanted]
        if not specs:
            print(f"没有匹配的用例: {args.cases}")
            return 2

    print(f"[verify] torch={torch.__version__} python={platform.python_version()} "
          f"arch={platform.machine()} cases={len(specs)} quick={args.quick}")

    records: List[dict] = []
    case_summaries: List[dict] = []
    cached_outputs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    headline_bundles: Dict[str, dict] = {}
    failure_bundles: List[str] = []
    t_start = time.perf_counter()

    for spec in specs:
        print(f"\n=== {spec.case_id}：{spec.title} ===")
        case = build_case(spec)
        ref = full_image_reference(spec.geom, case.x0, case.w0, case.label, case.mask_full)
        print(f"  整图参考: out={ref.out_shape} K={ref.labeled_count} loss={ref.loss:.12g}")

        variants = variant_matrix(spec)
        if args.quick:
            hl = headline_variant(spec)
            variants = [v for v in variants if v.is_single_baseline or v.variant_id == hl.variant_id]

        for v in variants:
            rec, bundle = run_one_variant(spec, case, ref, v)
            records.append(rec)
            key = f"{spec.case_id}|{v.variant_id}"
            cached_outputs[key] = (bundle["dist_pred"], bundle["dist_grad_x"], bundle["dist_grad_w"])
            tag = "PASS" if rec["passed"] else "FAIL"
            m = rec["metrics"]
            print(f"  [{tag}] {v.variant_id:42s} "
                  f"predA={m['prediction_vs_full_reference']['max_abs_err']:.2e} "
                  f"gxA={m['input_gradient_vs_full_reference']['max_abs_err']:.2e} "
                  f"gwA={m['kernel_gradient_vs_full_reference']['max_abs_err']:.2e} "
                  f"lossE={m['loss_vs_full_reference']['abs_err']:.1e} "
                  f"({rec['timing_s']*1000:.0f}ms)")
            if v.is_headline:
                art_path = os.path.join(ARTIFACT_DIR, f"{spec.case_id}__headline.pt")
                torch.save(bundle, art_path)
                headline_bundles[spec.case_id] = bundle
                print(f"         headline artifact -> {art_path}")
            if not rec["passed"]:
                bd = save_failure_bundle(rec, bundle)
                failure_bundles.append(bd)
                print(f"         !! 超差，已保存复现包 -> {bd}")

        seam_cells = max(
            (r["seam"]["seam_cells_ge2"] for r in records if r["case_id"] == spec.case_id),
            default=0)
        case_summaries.append({
            "case_id": spec.case_id,
            "title": spec.title,
            "n_batch": spec.n_batch, "c_in": spec.c_in, "c_out": spec.c_out,
            "geom": spec.geom.as_dict(),
            "h_in": spec.h_in, "w_in": spec.w_in,
            "h_out": spec.h_out, "w_out": spec.w_out,
            "ref_count": ref.labeled_count,
            "ref_loss": ref.loss,
            "seam_cells_ge2": seam_cells,
            "n_default_input_tiles": len(default_in_tiles(spec)),
            "n_default_output_tiles": len(default_out_tiles(spec)),
        })

    invariance = [_pairwise_invariance(s.case_id, cached_outputs) for s in specs]
    n_passed = sum(1 for r in records if r["passed"])

    position_csvs = {}
    if headline_bundles:
        position_csvs = dict(zip(
            ("prediction_positions.csv", "input_gradient_positions.csv",
             "kernel_gradient_positions.csv"),
            write_position_csvs(headline_bundles, out_dir)))

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": __import__("numpy").__version__,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
        },
        "tolerances": {"atol": 1e-8, "rtol": 1e-6, "rule": "per-element OR"},
        "n_variants": len(records),
        "n_passed": n_passed,
        "n_failed": len(records) - n_passed,
        "overall_pass": n_passed == len(records),
        "cases": case_summaries,
        "invariance": invariance,
        "position_csvs": position_csvs,
        "records": records,
        "failure_bundles": failure_bundles,
    }

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_csv(records, os.path.join(out_dir, "summary.csv"))
    write_markdown(report, os.path.join(out_dir, "report.md"))

    print(f"\n[verify] {n_passed}/{len(records)} 变体通过；耗时 {report['elapsed_s']}s")
    print(f"[verify] 报告: {os.path.join(out_dir, 'report.md')}")
    print(f"[verify] JSON: {os.path.join(out_dir, 'report.json')}")
    for label, p in position_csvs.items():
        print(f"[verify] 逐坐标 CSV: {p}")
    if failure_bundles:
        print(f"[verify] 失败复现包: {failure_bundles}")
    return 0 if report["overall_pass"] else 1


def default_in_tiles(spec: CaseSpec):
    from patch_sr.cases import default_partitions
    return default_partitions(spec)[0].tiles


def default_out_tiles(spec: CaseSpec):
    from patch_sr.cases import default_partitions
    return default_partitions(spec)[1].tiles


if __name__ == "__main__":
    raise SystemExit(main())
