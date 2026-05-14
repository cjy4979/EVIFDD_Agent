"""
Aggregate-only McNemar and EFT-derived field-failure analysis.

The current stored Flash/Pro agent results contain aggregate paired accuracies
but not per-sample paired predictions. Therefore this script reports an
aggregate lower-bound McNemar p-value: the smallest possible exact two-sided
binomial p-value compatible with the observed accuracy delta. Any additional
discordant pairs make the test less significant.
"""

import json
import math
import os


def exact_two_sided_mcnemar_p(d: int, smaller_side: int = 0) -> float:
    """Exact two-sided binomial McNemar p-value for d discordant pairs."""
    if d <= 0:
        return 1.0
    tail = sum(math.comb(d, k) * (0.5 ** d) for k in range(smaller_side + 1))
    return min(1.0, 2.0 * tail)


def mcnemar_from_accs(n: int, agent_acc: float, det_acc: float, label: str) -> dict:
    """
    Infer the minimum number of discordant pairs from paired accuracies.

    Let b = #(agent wrong, deterministic right) and
        c = #(agent right, deterministic wrong).
    Then |c-b| = n * |agent_acc - det_acc| and d=b+c >= |c-b|.
    The most significant possible exact McNemar test occurs when d is minimal
    and all discordant pairs go in one direction. That gives a lower bound on p.
    """
    delta = abs(agent_acc - det_acc)
    delta_count = int(round(n * delta))
    d_min = max(0, delta_count)
    p_lower_bound = exact_two_sided_mcnemar_p(d_min, 0)

    return {
        "label": label,
        "n": n,
        "agent_acc": agent_acc,
        "det_acc": det_acc,
        "delta_acc": round(agent_acc - det_acc, 4),
        "delta_count": delta_count,
        "min_discordant_pairs": d_min,
        "p_lower_bound": round(p_lower_bound, 4),
        "interpretation": (
            "Aggregate-only lower bound. The exact paired McNemar p-value "
            "requires per-sample prediction vectors and is >= this value."
        ),
    }


def pro_field_bounds(n: int = 210, n_fields: int = 7,
                     efs: float = 0.950, ucr: float = 0.162) -> dict:
    """
    Bound Pro per-field URR from aggregate EFT/URR.

    EFT gives the total number of failed field checks. URR gives the number of
    samples with at least one failed field. Without per-field logs, no specific
    field can be identified from aggregates alone.
    """
    total_checks = n * n_fields
    failed_checks = int(round((1.0 - efs) * total_checks))
    ucr_positive_samples = int(round(ucr * n))
    average_per_field_ucr = failed_checks / total_checks
    max_single_field_ucr = ucr_positive_samples / n
    min_largest_field_ucr = math.ceil(failed_checks / n_fields) / n

    return {
        "n": n,
        "n_fields": n_fields,
        "efs": efs,
        "ucr": ucr,
        "total_field_checks": total_checks,
        "total_failed_field_checks": failed_checks,
        "ucr_positive_samples": ucr_positive_samples,
        "mean_failed_fields_per_ucr_positive_sample": round(
            failed_checks / ucr_positive_samples, 2
        ),
        "average_per_field_ucr": round(average_per_field_ucr, 4),
        "max_single_field_ucr_upper_bound": round(max_single_field_ucr, 4),
        "largest_field_ucr_lower_bound": round(min_largest_field_ucr, 4),
        "interpretation": (
            "Aggregates imply multi-field failures: 74 failed checks across "
            "34 URR-positive samples, or about 2.2 failed fields per affected "
            "report. Any individual field can fail in at most the 34 affected "
            "samples (16.2%); at least one field must fail in at least 11 "
            "samples (5.2%)."
        ),
    }


def main():
    results = {
        "flash_agent_vs_det": mcnemar_from_accs(
            210, 0.7381, 0.7286, "Flash Agent vs Deterministic"
        ),
        "pro_agent_vs_det": mcnemar_from_accs(
            210, 0.7190, 0.7333, "Pro Agent vs Deterministic"
        ),
        "pro_per_field_bounds": pro_field_bounds(),
    }

    out = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "results",
        "mcnemar_analysis.json",
    )
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    for key, value in results.items():
        print(f"\n{key}")
        print(json.dumps(value, indent=2, ensure_ascii=False))
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()

