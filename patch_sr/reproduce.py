"""复跑一个失败复现包或任意 headline artifact，并给出分阶段诊断。

典型用法::

    .venv/bin/python -m patch_sr.reproduce --bundle patch_sr/results/failures/<case>__<variant>
    .venv/bin/python -m patch_sr.reproduce --artifact patch_sr/results/artifacts/case1_asym_sr__headline.pt

它会：
1. 用包内保存的 float64 权威张量重建独立整图参考（并与包内参考互校）；
2. 原样重跑出问题的变体；
3. 额外重跑**单块基线**与**同切法的 sorted+连续布局**探针；
4. 判定偏差属于：单块即存在 / 随分片出现 / 随顺序或视图布局出现 /
   预测已对齐后仅损失或梯度出错 / 本次未复现；
5. 把实测对照写入 ``recheck.json`` 并打印结论。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from dataclasses import asdict
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

from patch_sr.cases import CaseSpec, VariantSpec, LAYOUT_CONTIG, KERNEL_CONTIG  # noqa: E402
from patch_sr.metrics import compare_tensors  # noqa: E402
from patch_sr.reference import full_image_reference  # noqa: E402
from patch_sr.verify import run_one_variant  # noqa: E402


def spec_from_config(cfg: dict) -> CaseSpec:
    from patch_sr.geometry import ConvGeom
    return CaseSpec(
        case_id=cfg["case_id"],
        title=cfg["title"],
        n_batch=int(cfg["n_batch"]),
        c_in=int(cfg["c_in"]),
        c_out=int(cfg["c_out"]),
        geom=ConvGeom.from_dict(cfg["geom"]),
        h_in=int(cfg["h_in"]),
        w_in=int(cfg["w_in"]),
        in_cuts=tuple(int(x) for x in cfg["in_cuts"]),
        out_cuts=tuple(int(x) for x in cfg["out_cuts"]),
        seed=int(cfg["seed"]),
        unlabeled_tiles=tuple(int(x) for x in cfg["unlabeled_tiles"]),
        masked_tiles={int(k): (int(v[0]), float(v[1]))
                      for k, v in cfg["masked_tiles"].items()},
        extra_partitions=tuple(
            (p["name"], tuple(int(x) for x in p["in_rows"]),
             tuple(int(x) for x in p["in_cols"]),
             tuple(int(x) for x in p["out_rows"]),
             tuple(int(x) for x in p["out_cols"]))
            for p in cfg["extra_partitions"]),
        sparse_only_tile=cfg.get("sparse_only_tile"),
    )


def _brief(rec: dict) -> dict:
    m = rec["metrics"]
    return {
        "variant_id": rec["variant_id"],
        "passed": rec["passed"],
        "loss_distributed": rec["loss_distributed"],
        "loss_reference": rec["loss_reference"],
        "pred_max_abs": m["prediction_vs_full_reference"]["max_abs_err"],
        "pred_max_rel": m["prediction_vs_full_reference"]["max_rel_err_on_nonzero"],
        "pred_or_fail": m["prediction_vs_full_reference"]["n_or_fail"],
        "gx_max_abs": m["input_gradient_vs_full_reference"]["max_abs_err"],
        "gx_max_rel": m["input_gradient_vs_full_reference"]["max_rel_err_on_nonzero"],
        "gx_or_fail": m["input_gradient_vs_full_reference"]["n_or_fail"],
        "gw_max_abs": m["kernel_gradient_vs_full_reference"]["max_abs_err"],
        "gw_max_rel": m["kernel_gradient_vs_full_reference"]["max_rel_err_on_nonzero"],
        "gw_or_fail": m["kernel_gradient_vs_full_reference"]["n_or_fail"],
        "loss_abs_err": m["loss_vs_full_reference"]["abs_err"],
        "loss_rel_err": m["loss_vs_full_reference"]["rel_err"],
    }


def diagnose(exact: dict, single: dict, clean: Optional[dict]) -> str:
    exact_m = exact["metrics"]
    pred_ok = exact_m["prediction_vs_full_reference"]["passed_or_gate"]
    grad_ok = (exact_m["input_gradient_vs_full_reference"]["passed_or_gate"]
               and exact_m["kernel_gradient_vs_full_reference"]["passed_or_gate"]
               and exact_m["loss_vs_full_reference"]["passed_or_gate"])
    single_ok = single["passed"]
    clean_ok = clean["passed"] if clean is not None else True

    if single_ok and not exact["passed"]:
        if clean is not None and clean_ok:
            if pred_ok and not grad_ok:
                return ("预测在所有探针中均已对齐，超差只出现在损失或两类梯度阶段"
                        "（检查全局 K 缩放、掩码展开、反向路由切片或核梯度求和顺序）。")
            return ("单块基线与同切法连续布局均对齐，仅原变体超差：偏差随片块到达顺序或"
                    "张量视图布局出现（检查消息累加顺序、非连续视图上的算子/梯度路径）。")
        if clean is not None and not clean_ok:
            return ("单块基线对齐，但同一套切法在 sorted+连续布局下即超差：偏差随分片本身"
                    "出现（检查路由坐标、接缝切片落点、跨片累加或梯度回传拼装），与顺序/布局无关。")
    if not single_ok:
        return ("单块（未分片）变体已经超差：问题在几何语义、与 PyTorch 语义的对应或"
                "数值门限/参考本身，应先修单块路径再看分片。")
    if exact["passed"]:
        return "本次复跑原变体已在门限内，未复现超差；可对比 recheck.json 中实测误差判断是否为顺序相关抖动。"
    return "存在超差但未落入上述单块/分片/阶段分类，请查看 recheck.json 的逐项误差。"


def run_file(path: str, write_recheck: bool = True) -> dict:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    spec = spec_from_config(bundle["spec_config"])
    case = types.SimpleNamespace(
        x0=bundle["x0"], w0=bundle["w0"], label=bundle["label"],
        mask_full=bundle["mask_full"])

    ref = full_image_reference(spec.geom, case.x0, case.w0, case.label, case.mask_full)
    # 包内参考与即时重算参考互校（同一确定性数据应一致到浮点求和顺序）。
    ref_integrity = {
        "pred_max_abs_vs_saved": float((ref.pred - bundle["ref_pred"]).abs().max()),
        "gx_max_abs_vs_saved": float((ref.grad_x - bundle["ref_grad_x"]).abs().max()),
        "gw_max_abs_vs_saved": float((ref.grad_w - bundle["ref_grad_w"]).abs().max()),
    }

    vcfg = bundle["variant_config"]
    exact_v = VariantSpec(**vcfg)
    exact_rec, _ = run_one_variant(spec, case, ref, exact_v)

    single_v = VariantSpec("single_block", "single", "sorted", 0,
                           LAYOUT_CONTIG, KERNEL_CONTIG,
                           is_single_baseline=True)
    single_rec, _ = run_one_variant(spec, case, ref, single_v)

    clean_rec = None
    pname = exact_v.part_name
    if pname != "single":
        clean_v = VariantSpec(f"{pname}__sorted_contig__recheck", pname,
                              "sorted", 0, LAYOUT_CONTIG, KERNEL_CONTIG)
        clean_rec, _ = run_one_variant(spec, case, ref, clean_v)

    diagnosis = diagnose(exact_rec, single_rec, clean_rec)
    result = {
        "bundle_file": os.path.abspath(path),
        "case_id": spec.case_id,
        "exact_variant": _brief(exact_rec),
        "single_block_probe": _brief(single_rec),
        "same_cuts_sorted_contig_probe": _brief(clean_rec) if clean_rec else None,
        "reference_recompute_integrity": ref_integrity,
        "diagnosis": diagnosis,
    }

    print("=" * 78)
    print(f"复跑: {path}")
    print(f"用例: {spec.case_id}  原变体: {exact_v.variant_id}")
    for name, b in [("原变体", result["exact_variant"]),
                    ("单块基线", result["single_block_probe"]),
                    ("同切法 sorted+连续", result["same_cuts_sorted_contig_probe"])]:
        if b is None:
            continue
        print(f"  [{name}] passed={b['passed']} "
              f"pred abs/rel={b['pred_max_abs']:.3e}/{b['pred_max_rel']:.3e} "
              f"gx={b['gx_max_abs']:.3e}/{b['gx_max_rel']:.3e} "
              f"gw={b['gw_max_abs']:.3e}/{b['gw_max_rel']:.3e} "
              f"lossE={b['loss_abs_err']:.3e}")
    print(f"  参考重算互校 max|Δ|: pred={ref_integrity['pred_max_abs_vs_saved']:.2e} "
          f"gx={ref_integrity['gx_max_abs_vs_saved']:.2e} "
          f"gw={ref_integrity['gw_max_abs_vs_saved']:.2e}")
    print("-" * 78)
    print(f"诊断: {diagnosis}")
    print("=" * 78)

    if write_recheck:
        if os.path.basename(path) == "bundle.pt":
            out_path = os.path.join(os.path.dirname(path), "recheck.json")
        else:
            out_path = os.path.join(os.path.dirname(path),
                                    f"recheck_{os.path.splitext(os.path.basename(path))[0]}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"已写入 {out_path}")
    return result


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description="复现分片对照偏差包/artifact")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bundle", help="失败包目录（内含 bundle.pt）")
    g.add_argument("--artifact", help="headline/failure 的 .pt 文件")
    args = p.parse_args(argv)
    if args.bundle:
        path = os.path.join(args.bundle, "bundle.pt")
        if not os.path.isfile(path):
            print(f"找不到 {path}")
            return 2
    else:
        path = args.artifact
        if not os.path.isfile(path):
            print(f"找不到 {path}")
            return 2
    run_file(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
