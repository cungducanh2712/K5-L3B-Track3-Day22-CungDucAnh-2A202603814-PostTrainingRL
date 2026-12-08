"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return type(value) is int


def _is_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải cùng tập ID và không rỗng.")
    if not (_is_int(iters) and iters > 0 and _is_int(seed)):
        raise ValueError("iters phải là int dương và seed là int.")
    for key in a:
        if not _is_str(key) or not _is_str(families[key]):
            raise ValueError("ID và họ phải là str khác rỗng.")
        if not _is_number(a[key]) or not _is_number(b[key]):
            raise ValueError("Giá trị phải là số hữu hạn.")
    grouped = {}
    for key in sorted(a):
        grouped.setdefault(families[key], []).append(a[key] - b[key])
    groups = [grouped[name] for name in sorted(grouped)]
    total = sum(len(g) for g in groups)
    estimate = sum(d for g in groups for d in g) / total
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for deltas in groups:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo_idx = max(0, -(-25 * iters // 1000) - 1)
    hi_idx = min(iters - 1, -(-975 * iters // 1000) - 1)
    return (estimate, means[lo_idx], means[hi_idx])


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple)) or not k_list
            or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải gồm int dương duy nhất.")
    pairs = {}
    families_of = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            if not _is_str(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng.")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} phải là bool.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        pair = (row["checkpoint"], row["id"])
        if families_of.setdefault(pair, row["family"]) != row["family"]:
            raise ValueError("Một cặp checkpoint và id chỉ có một họ.")
        bucket = pairs.setdefault(pair, [])
        if any(other["sample_idx"] == row["sample_idx"] for other in bucket):
            raise ValueError("Trùng sample_idx trong cặp.")
        bucket.append(row)
    for pair, bucket in pairs.items():
        normal = [r for r in bucket if not r["greedy"]]
        if not normal or sum(r["greedy"] for r in bucket) != 1:
            raise ValueError("Mỗi cặp cần ít nhất một mẫu thường và đúng một greedy.")
        if any(k > len(normal) for k in k_list):
            raise ValueError("k vượt số mẫu thường.")

    def stats(group_rows, group_pairs):
        out = {}
        for k in k_list:
            values = []
            for bucket in group_pairs:
                normal = [r for r in bucket if not r["greedy"]]
                values.append(pass_at_k(len(normal), sum(r["correct"] for r in normal), k))
            out[f"pass_at_{k}"] = sum(values) / len(values)
        greedy = [r for r in group_rows if r["greedy"]]
        out["greedy_accuracy"] = sum(r["correct"] for r in greedy) / len(greedy)
        out["format_rate"] = sum(r["formatted"] for r in group_rows) / len(group_rows)
        out["truncation_rate"] = sum(r["truncated"] for r in group_rows) / len(group_rows)
        out["mean_length"] = sum(r["length"] for r in group_rows) / len(group_rows)
        return out

    result = {}
    for checkpoint in sorted({pair[0] for pair in pairs}):
        selected = {pair: bucket for pair, bucket in pairs.items() if pair[0] == checkpoint}
        all_rows = [r for bucket in selected.values() for r in bucket]
        summary = stats(all_rows, list(selected.values()))
        by_family = {}
        for family in sorted({families_of[pair] for pair in selected}):
            fam_pairs = [bucket for pair, bucket in selected.items() if families_of[pair] == family]
            by_family[family] = stats([r for bucket in fam_pairs for r in bucket], fam_pairs)
        summary["by_family"] = by_family
        result[checkpoint] = summary
    return result
