"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là số nguyên (không phải bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError(f"Miền không hợp lệ: n={n}, c={c}, k={k}.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError(f"iters phải là int dương: {iters!r}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed phải là int: {seed!r}")

    grouped: dict[str, list[str]] = {}
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError(f"ID không hợp lệ: {task_id!r}")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Giá trị điểm không hợp lệ tại ID {task_id!r}.")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ không hợp lệ tại ID {task_id!r}: {fam!r}")
        grouped.setdefault(fam, []).append(task_id)

    sorted_families = sorted(grouped.keys())
    deltas_by_family: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted_families:
        fam_ids = sorted(grouped[fam])
        fam_deltas = [float(a[tid]) - float(b[tid]) for tid in fam_ids]
        deltas_by_family.append(fam_deltas)
        all_deltas.extend(fam_deltas)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for fam_deltas in deltas_by_family:
            m = len(fam_deltas)
            for _ in range(m):
                acc += fam_deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_group_metrics(rows: list[dict], by_id: dict[str, dict], k_values: list[int]) -> dict:
    num_ids = len(by_id)
    total_rows = len(rows)
    out: dict[str, float] = {}
    for k in k_values:
        out[f"pass_at_{k}"] = float(
            sum(pass_at_k(info["n_sampled"], info["c_sampled"], k) for info in by_id.values()) / num_ids
        )
    out["greedy_accuracy"] = float(sum(info["greedy_correct"] for info in by_id.values()) / num_ids)
    out["format_rate"] = float(sum(1 for r in rows if r["formatted"]) / total_rows)
    out["truncation_rate"] = float(sum(1 for r in rows if r["truncated"]) / total_rows)
    out["mean_length"] = float(sum(r["length"] for r in rows) / total_rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, str) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy các số nguyên dương.")
    k_values: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_strict_int(k) or k < 1 or k in seen_k:
            raise ValueError(f"k_list không hợp lệ: {k_list!r}")
        seen_k.add(k)
        k_values.append(k)
    if not k_values:
        raise ValueError("k_list không được rỗng.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    by_ckpt_rows: dict[str, list[dict]] = {}
    by_ckpt_id: dict[str, dict[str, dict]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"sample_idx không hợp lệ: {sample_idx!r}")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1: {correct!r}")
        if not _is_strict_int(length) or length < 0:
            raise ValueError(f"length phải là int không âm: {length!r}")

        by_ckpt_rows.setdefault(ckpt, []).append(row)
        ckpt_ids = by_ckpt_id.setdefault(ckpt, {})
        info = ckpt_ids.get(tid)
        if info is None:
            info = {
                "family": fam,
                "sample_indices": set(),
                "n_sampled": 0,
                "c_sampled": 0,
                "greedy_count": 0,
                "greedy_correct": 0,
            }
            ckpt_ids[tid] = info
        else:
            if info["family"] != fam:
                raise ValueError(f"ID {tid!r} thuộc nhiều họ trong checkpoint {ckpt!r}.")

        if sample_idx in info["sample_indices"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho ({ckpt!r}, {tid!r}).")
        info["sample_indices"].add(sample_idx)

        if greedy:
            info["greedy_count"] += 1
            info["greedy_correct"] += correct
        else:
            info["n_sampled"] += 1
            info["c_sampled"] += correct

    max_k = max(k_values)
    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt_rows.keys()):
        ckpt_ids = by_ckpt_id[ckpt]
        for tid, info in ckpt_ids.items():
            if info["n_sampled"] < 1 or info["greedy_count"] != 1:
                raise ValueError(f"({ckpt!r}, {tid!r}) phải có >= 1 mẫu thường và đúng 1 mẫu greedy.")
            if max_k > info["n_sampled"]:
                raise ValueError(f"k={max_k} vượt quá số mẫu thường {info['n_sampled']} của ({ckpt!r}, {tid!r}).")

        ckpt_rows = by_ckpt_rows[ckpt]
        summary = _compute_group_metrics(ckpt_rows, ckpt_ids, k_values)

        fam_rows: dict[str, list[dict]] = {}
        fam_ids: dict[str, dict[str, dict]] = {}
        for row in ckpt_rows:
            fam_rows.setdefault(row["family"], []).append(row)
        for tid, info in ckpt_ids.items():
            fam_ids.setdefault(info["family"], {})[tid] = info

        summary["by_family"] = {
            fam: _compute_group_metrics(fam_rows[fam], fam_ids[fam], k_values)
            for fam in sorted(fam_rows.keys())
        }
        result[ckpt] = summary

    return result
