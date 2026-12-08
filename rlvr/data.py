"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi str.")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_add() -> str:
        nonlocal pos
        left = parse_mul()
        while True:
            skip_ws()
            if pos < n and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_mul()
                if op == "+":
                    a, b = (left, right) if left <= right else (right, left)
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_mul() -> str:
        nonlocal pos
        left = parse_primary()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_primary()
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_primary() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Biểu thức kết thúc sớm.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_add()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng ')'.")
            pos += 1
            return inner
        start = pos
        if ch == "-":
            if pos + 1 < n and "0" <= expr[pos + 1] <= "9":
                pos += 1
            else:
                raise ValueError("Dấu âm chỉ được đứng liền trước chữ số ASCII.")
        if pos < n and "0" <= expr[pos] <= "9":
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            return str(int(expr[start:pos]))
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}: {ch!r}")

    result = parse_add()
    skip_ws()
    if pos != n:
        raise ValueError(f"Ký tự dư thừa trong biểu thức tại vị trí {pos}: {expr[pos]!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(heldout_families, str) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families phải là tập hợp các tên họ hợp lệ.")
    heldout_set = set()
    for family in heldout_families:
        if not _is_nonempty_str(family):
            raise ValueError("Tên họ trong heldout_families phải là chuỗi khác rỗng.")
        heldout_set.add(family)

    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("prompt phải là danh sách message dạng dict.")
        if split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError(f"Họ {family!r} không thuộc heldout_families nhưng có split='heldout'.")
            target_split = split

        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON.") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, row_id, p_hash, fp, target_split, row))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row_id, p_hash, fp, target_split, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    p_val = float(p)
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    validated = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"Trùng ID trong passrates: {row_id!r}")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError(f"c phải là số nguyên trong [0, 8]: {c!r}")
        if "n" in row:
            row_n = row["n"]
            if not _is_strict_int(row_n) or row_n != 8:
                raise ValueError(f"Trường n nếu có phải bằng 8: {row_n!r}")
        seen_ids.add(row_id)
        validated.append((row_id, family, c))
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là số nguyên thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [item for item in validated if lo <= item[2] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if not per_family:
        return [item[0] for item in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row_id, family, _ in eligible:
        by_family.setdefault(family, deque()).append(row_id)

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    if isinstance(ids, str) or not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách ID.")

    validated = _validate_passrates(passrates)
    c_by_id = {row_id: c for row_id, _, c in validated}

    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in c_by_id:
            raise ValueError(f"ID thiếu hoặc không hợp lệ: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"ID lặp trong danh sách ids: {task_id!r}")
        seen.add(task_id)
        probs.append(zero_std_prob(c_by_id[task_id] / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
