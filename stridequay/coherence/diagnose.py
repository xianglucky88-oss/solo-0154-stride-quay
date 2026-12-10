"""Stage-by-stage diagnosis of sharded-vs-reference coherence results.

The triage order mirrors how a broken sharded trainer fails:

1. ``window_inclusion`` -- the set of complete windows actually planned
   (cross-seam / missing-channel / cross-record handling);
2. ``frequency_results`` -- coherence, single-sided PSD and the floor mask at
   the target bins once the window set is identical;
3. ``gradient_attribution`` -- coordinate-addressed gradients, including
   zero-gradient guarantees for samples outside participating windows.

The first stage with a material mismatch is the actionable root cause; later
stages are only checked when the earlier ones agree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .engine import BatchResult

STAGE_WINDOWS = "window_inclusion"
STAGE_FREQUENCY = "frequency_results"
STAGE_GRADIENTS = "gradient_attribution"
STAGE_MATCHED = "matched"

WINDOW_KEY_TOL = 0  # window identity sets are compared exactly
FREQ_ABS_TOL = 1e-10
LOSS_ABS_TOL = 1e-8
GRAD_ABS_TOL = 1e-6
GRAD_REL_TOL = 1e-6

FIX_RECOMMENDATIONS = {
    STAGE_WINDOWS: (
        "差异首先出在窗是否纳入：以每条记录给定的窗格原点为唯一候选计划，"
        "按 (记录, 通道, 原采样位置) 经片段覆盖索引只读解析窗口；"
        "跨片段接缝的窗要拼齐各段只读样本，两路在原记录内都完整才纳入，"
        "缺采窗口剔除，且窗绝不跨记录凑。修正点在分片规划/覆盖路由层；"
        "此时谱口径与梯度公式无需改动，调学习率或改 PSD 归一都不能消除损失差。"
    ),
    STAGE_FREQUENCY: (
        "窗集合已一致，差异首先出在频点结果：核对 Welch 口径——保留直流、"
        "不去趋势；窗权重能量按 fs*sum(w^2) 归一；单边 PSD 在 DC/Nyquist 因子为 1、"
        "其余频点因子为 2；先对窗口周期图等权平均再计算 "
        "|Sxy|^2/(Sxx*Syy)；功率下限作用于单边 PSD 且两路严格高于下限才交付。"
        "修正点在谱计算/门控；若只对齐损失标量而不逐频点比对，会掩盖门控频点集合的差异。"
    ),
    STAGE_GRADIENTS: (
        "前向损失与频点结果已一致，差异首先出在梯度的采样归属：梯度必须按 "
        "(记录, 通道, 原采样位置) 散射，片段局部下标要加 fragment.offset，"
        "重叠窗对同一位置的贡献要累加，未被任何有效窗覆盖的位置严格为零，"
        "并按端/片段回填对齐的局部梯度。此阶段错误时校验损失可能完全相同，"
        "训练却在错误的采样上更新，因此必须用坐标级梯度比对和零梯度检查才能发现。"
    ),
    STAGE_MATCHED: (
        "窗集合、频点结果与梯度归属全部一致：分片、到达顺序和可读张量视图"
        "不再改变结果，分片训练与整段校验已是同一口径。"
    ),
}


@dataclass(slots=True)
class GradientDiff:
    max_abs: float = 0.0
    max_rel: float = 0.0
    coordinates_compared: int = 0
    mismatches: int = 0
    spurious_nonzero: int = 0   # reference zero, candidate nonzero
    lost_nonzero: int = 0       # reference nonzero, candidate zero
    worst_coordinate: tuple[str, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "coordinates_compared": self.coordinates_compared,
            "mismatches": self.mismatches,
            "spurious_nonzero": self.spurious_nonzero,
            "lost_nonzero": self.lost_nonzero,
            "worst_coordinate": list(self.worst_coordinate) if self.worst_coordinate else None,
        }


@dataclass(slots=True)
class StageReport:
    stage: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)
    message: str = ""


@dataclass(slots=True)
class DiagnosisReport:
    first_failing_stage: str
    matched: bool
    loss_reference: float
    loss_candidate: float
    loss_abs_error: float
    loss_rel_error: float
    window_stage: StageReport
    frequency_stage: StageReport
    gradient_stage: StageReport
    gradient_diff: GradientDiff
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_failing_stage": self.first_failing_stage,
            "matched": self.matched,
            "loss_reference": self.loss_reference,
            "loss_candidate": self.loss_candidate,
            "loss_abs_error": self.loss_abs_error,
            "loss_rel_error": self.loss_rel_error,
            "window_stage": {
                "stage": self.window_stage.stage,
                "passed": self.window_stage.passed,
                "message": self.window_stage.message,
                "detail": self.window_stage.detail,
            },
            "frequency_stage": {
                "stage": self.frequency_stage.stage,
                "passed": self.frequency_stage.passed,
                "message": self.frequency_stage.message,
                "detail": self.frequency_stage.detail,
            },
            "gradient_stage": {
                "stage": self.gradient_stage.stage,
                "passed": self.gradient_stage.passed,
                "message": self.gradient_stage.message,
                "detail": self.gradient_stage.detail,
            },
            "gradient_diff": self.gradient_diff.to_dict(),
            "recommendation": self.recommendation,
        }

    def render_text(self) -> str:
        lines = [
            "=== Coherence batch diagnosis ===",
            f"loss reference={self.loss_reference:.12g} candidate={self.loss_candidate:.12g} "
            f"abs={self.loss_abs_error:.3e} rel={self.loss_rel_error:.3e}",
            f"[1] window_inclusion   : {'PASS' if self.window_stage.passed else 'FAIL'} "
            f"- {self.window_stage.message}",
            f"[2] frequency_results  : {'PASS' if self.frequency_stage.passed else 'FAIL'} "
            f"- {self.frequency_stage.message}",
            f"[3] gradient_attribution: {'PASS' if self.gradient_stage.passed else 'FAIL'} "
            f"- {self.gradient_stage.message}",
            f"first failing stage    : {self.first_failing_stage}",
            f"advice                 : {self.recommendation}",
        ]
        return "\n".join(lines)


def _rel_error(actual: float, reference: float) -> float:
    scale = max(abs(reference), abs(actual), 1e-300)
    return abs(actual - reference) / scale


def compare_gradient_maps(
    reference: dict[str, tuple[Sequence[float], Sequence[float]]],
    candidate: dict[str, tuple[Sequence[float], Sequence[float]]],
    *,
    abs_tol: float = GRAD_ABS_TOL,
    rel_tol: float = GRAD_REL_TOL,
) -> GradientDiff:
    diff = GradientDiff()
    record_ids = sorted(set(reference) | set(candidate))
    worst = 0.0
    for record_id in record_ids:
        if record_id not in reference or record_id not in candidate:
            # Missing record gradients are a total attribution failure.
            lengths_ref = len(reference.get(record_id, ([], []))[0])
            diff.coordinates_compared += 2 * lengths_ref
            diff.mismatches += 2 * lengths_ref
            diff.spurious_nonzero += 2 * lengths_ref if record_id not in reference else 0
            diff.lost_nonzero += 2 * lengths_ref if record_id not in candidate else 0
            continue
        for channel in (0, 1):
            g_ref = reference[record_id][channel]
            g_cand = candidate[record_id][channel]
            length = max(len(g_ref), len(g_cand))
            for position in range(length):
                ref_value = g_ref[position] if position < len(g_ref) else 0.0
                cand_value = g_cand[position] if position < len(g_cand) else 0.0
                diff.coordinates_compared += 1
                abs_error = abs(cand_value - ref_value)
                rel_error = _rel_error(cand_value, ref_value)
                diff.max_abs = max(diff.max_abs, abs_error)
                diff.max_rel = max(diff.max_rel, rel_error)
                if abs_error > worst:
                    worst = abs_error
                    diff.worst_coordinate = (record_id, channel, position, 0)
                if not (abs_error <= abs_tol or rel_error <= rel_tol):
                    diff.mismatches += 1
                if ref_value == 0.0 and cand_value != 0.0:
                    diff.spurious_nonzero += 1
                if ref_value != 0.0 and cand_value == 0.0:
                    diff.lost_nonzero += 1
    return diff


def _window_stage(reference: BatchResult, candidate: BatchResult) -> StageReport:
    ref_keys = list(reference.window_keys)
    cand_keys = list(candidate.window_keys)
    ref_set = set(ref_keys)
    cand_set = set(cand_keys)
    missing = sorted(ref_set - cand_set)
    extra = sorted(cand_set - ref_set)
    order_changed = ref_keys != cand_keys and not missing and not extra
    passed = not missing and not extra
    detail = {
        "reference_windows": len(ref_keys),
        "candidate_windows": len(cand_keys),
        "missing_keys": [list(key) for key in missing[:50]],
        "extra_keys": [list(key) for key in extra[:50]],
        "order_changed": order_changed,
        "reference_invalid": len(reference.invalid_windows),
        "candidate_invalid": len(candidate.invalid_windows),
    }
    if passed:
        message = f"identical canonical window set ({len(ref_keys)} windows)"
    else:
        message = (
            f"window sets differ: {len(missing)} missing, {len(extra)} extra "
            f"(ref={len(ref_keys)}, cand={len(cand_keys)})"
        )
    return StageReport(STAGE_WINDOWS, passed, detail, message)


def _frequency_stage(reference: BatchResult, candidate: BatchResult) -> StageReport:
    count = min(len(reference.coherence), len(candidate.coherence))
    max_coh_abs = 0.0
    worst_bin = None
    for j in range(count):
        error = abs(reference.coherence[j] - candidate.coherence[j])
        if error > max_coh_abs:
            max_coh_abs = error
            worst_bin = reference.bins[j]
    max_psd0 = max(
        (abs(a - b) for a, b in zip(reference.psd_channel0, candidate.psd_channel0)),
        default=0.0,
    )
    max_psd1 = max(
        (abs(a - b) for a, b in zip(reference.psd_channel1, candidate.psd_channel1)),
        default=0.0,
    )
    mask_equal = reference.valid_mask == candidate.valid_mask
    passed = max_coh_abs <= FREQ_ABS_TOL and mask_equal and max_psd0 <= FREQ_ABS_TOL and max_psd1 <= FREQ_ABS_TOL
    detail = {
        "max_coherence_abs_error": max_coh_abs,
        "worst_bin": worst_bin,
        "max_psd0_abs_error": max_psd0,
        "max_psd1_abs_error": max_psd1,
        "mask_equal": mask_equal,
        "reference_valid_bins": list(reference.valid_bins),
        "candidate_valid_bins": list(candidate.valid_bins),
        "reference_coherence": list(reference.coherence),
        "candidate_coherence": list(candidate.coherence),
        "reference_mask": list(reference.valid_mask),
        "candidate_mask": list(candidate.valid_mask),
    }
    if passed:
        message = (
            f"coherence/PSD/mask agree at {count} targets "
            f"(max |dC|={max_coh_abs:.2e})"
        )
    else:
        reasons = []
        if max_coh_abs > FREQ_ABS_TOL:
            reasons.append(f"max |dC|={max_coh_abs:.3e} at bin {worst_bin}")
        if not mask_equal:
            reasons.append(
                f"floor mask differs ref={list(reference.valid_bins)} "
                f"cand={list(candidate.valid_bins)}"
            )
        if max_psd0 > FREQ_ABS_TOL or max_psd1 > FREQ_ABS_TOL:
            reasons.append(f"PSD drift ({max_psd0:.3e}/{max_psd1:.3e})")
        message = "; ".join(reasons)
    return StageReport(STAGE_FREQUENCY, passed, detail, message)


def diagnose_against_reference(
    reference: BatchResult,
    candidate: BatchResult,
    *,
    grad_abs_tol: float = GRAD_ABS_TOL,
    grad_rel_tol: float = GRAD_REL_TOL,
) -> DiagnosisReport:
    """Run the ordered three-stage diagnosis and return the first failure."""
    loss_abs = abs(reference.loss - candidate.loss)
    loss_rel = _rel_error(candidate.loss, reference.loss)

    window_stage = _window_stage(reference, candidate)
    if not window_stage.passed:
        first = STAGE_WINDOWS
        frequency_stage = StageReport(STAGE_FREQUENCY, True, {"skipped": True},
                                      "skipped: window set already differs")
        gradient_stage = StageReport(STAGE_GRADIENTS, True, {"skipped": True},
                                     "skipped: earlier stage failed")
        gradient_diff = GradientDiff()
    else:
        frequency_stage = _frequency_stage(reference, candidate)
        if not frequency_stage.passed:
            first = STAGE_FREQUENCY
            gradient_stage = StageReport(STAGE_GRADIENTS, True, {"skipped": True},
                                         "skipped: frequency results already differ")
            gradient_diff = GradientDiff()
        else:
            gradient_diff = compare_gradient_maps(
                reference.gradients, candidate.gradients,
                abs_tol=grad_abs_tol, rel_tol=grad_rel_tol,
            )
            grad_passed = gradient_diff.mismatches == 0
            gradient_stage = StageReport(
                STAGE_GRADIENTS, grad_passed, gradient_diff.to_dict(),
                "gradients agree within tolerances" if grad_passed else (
                    f"{gradient_diff.mismatches} coordinates exceed tol "
                    f"(max_abs={gradient_diff.max_abs:.3e}, max_rel={gradient_diff.max_rel:.3e}); "
                    f"spurious zeros/nonzeros={gradient_diff.spurious_nonzero}/"
                    f"{gradient_diff.lost_nonzero}"
                ),
            )
            first = STAGE_MATCHED if grad_passed else STAGE_GRADIENTS

    return DiagnosisReport(
        first_failing_stage=first,
        matched=first == STAGE_MATCHED,
        loss_reference=reference.loss,
        loss_candidate=candidate.loss,
        loss_abs_error=loss_abs,
        loss_rel_error=loss_rel,
        window_stage=window_stage,
        frequency_stage=frequency_stage,
        gradient_stage=gradient_stage,
        gradient_diff=gradient_diff,
        recommendation=FIX_RECOMMENDATIONS[first],
    )


def assert_invariance(
    reference: BatchResult,
    candidate: BatchResult,
    *,
    loss_atol: float = LOSS_ABS_TOL,
    loss_rtol: float = LOSS_ABS_TOL,
    grad_atol: float = GRAD_ABS_TOL,
    grad_rtol: float = GRAD_REL_TOL,
) -> dict[str, Any]:
    """Hard acceptance check used by the verification harness."""
    loss_abs = abs(reference.loss - candidate.loss)
    loss_rel = _rel_error(candidate.loss, reference.loss)
    loss_ok = loss_abs <= loss_atol or loss_rel <= loss_rtol
    grad_diff = compare_gradient_maps(
        reference.gradients, candidate.gradients,
        abs_tol=grad_atol, rel_tol=grad_rtol,
    )
    grad_ok = grad_diff.mismatches == 0
    keys_ok = reference.window_keys == candidate.window_keys
    mask_ok = reference.valid_mask == candidate.valid_mask
    coh_max = max(
        (abs(a - b) for a, b in zip(reference.coherence, candidate.coherence)),
        default=0.0,
    )
    if not (loss_ok and grad_ok and keys_ok and mask_ok and coh_max <= FREQ_ABS_TOL):
        raise AssertionError(
            f"invariance failed: loss_abs={loss_abs:.3e} loss_rel={loss_rel:.3e} "
            f"(ok={loss_ok}); grad max_abs={grad_diff.max_abs:.3e} "
            f"max_rel={grad_diff.max_rel:.3e} mismatches={grad_diff.mismatches} "
            f"(ok={grad_ok}); keys_ok={keys_ok}; mask_ok={mask_ok}; "
            f"coh_max={coh_max:.3e}"
        )
    return {
        "loss_abs_error": loss_abs,
        "loss_rel_error": loss_rel,
        "loss_ok": loss_ok,
        "grad_max_abs": grad_diff.max_abs,
        "grad_max_rel": grad_diff.max_rel,
        "grad_mismatches": grad_diff.mismatches,
        "grad_coordinates": grad_diff.coordinates_compared,
        "grad_ok": grad_ok,
        "window_keys_equal": keys_ok,
        "mask_equal": mask_ok,
        "coherence_max_abs": coh_max,
    }
