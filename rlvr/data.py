"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash

_TOKEN = re.compile(r"\s*(?:(-?[0-9]+)|(.))", re.ASCII)
_SPLITS = ("train_pool", "dev", "heldout")


def _tokenize(expr: str) -> list:
    tokens, pos = [], 0
    expr = expr.rstrip()
    while pos < len(expr):
        match = _TOKEN.match(expr, pos)
        if match is None:
            raise ValueError("Biểu thức sai cú pháp.")
        number, other = match.groups()
        if number is not None:
            tokens.append(("num", int(number)))
        elif other in "+-*()":
            tokens.append(("op", other))
        else:
            raise ValueError(f"Ký tự ngoài miền: {other!r}")
        pos = match.end()
    return tokens


def _canonical_tree(tokens: list) -> str:
    # Số âm: "-" dính liền literal chỉ hợp lệ ở vị trí toán hạng; ở vị trí
    # toán tử, "3-4" phải được đọc là phép trừ. Tokenizer gộp "-4" thành số
    # nên tách lại ở đây khi đang cần một toán tử.
    fixed = []
    for kind, value in tokens:
        expecting_operand = not fixed or fixed[-1] in (("op", "+"), ("op", "-"), ("op", "*"), ("op", "("))
        if kind == "num" and not expecting_operand and value < 0:
            fixed.append(("op", "-"))
            fixed.append(("num", -value))
        else:
            fixed.append((kind, value))
    tokens = fixed
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def combine(left, op, right):
        if op in "+*" and right < left:
            left, right = right, left
        return "(" + left + op + right + ")"

    def factor():
        nonlocal pos
        token = peek()
        if token is None:
            raise ValueError("Biểu thức thiếu toán hạng.")
        pos += 1
        if token[0] == "num":
            return str(token[1])
        if token == ("op", "("):
            inner = expr_()
            if peek() != ("op", ")"):
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return inner
        raise ValueError("Biểu thức sai cú pháp.")

    def term():
        nonlocal pos
        node = factor()
        while peek() == ("op", "*"):
            pos += 1
            node = combine(node, "*", factor())
        return node

    def expr_():
        nonlocal pos
        node = term()
        while peek() in (("op", "+"), ("op", "-")):
            op = peek()[1]
            pos += 1
            node = combine(node, op, term())
        return node

    result = expr_()
    if pos != len(tokens):
        raise ValueError("Biểu thức còn ký tự thừa.")
    return result


def _plain_int(value, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} phải là int.")
    return value


def _check_passrates(passrates) -> dict:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family = row.get("id"), row.get("family")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("id và family phải là str khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        if not 0 <= _plain_int(row.get("c"), "c") <= 8:
            raise ValueError("c phải trong [0, 8].")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n phải bằng 8.")
        by_id[task_id] = row
    return by_id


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical_tree(_tokenize(expr))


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout = set(heldout_families)
    checked = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng.")
        if not isinstance(row.get("expr"), str) or not isinstance(row.get("prompt"), list):
            raise ValueError("expr phải là str và prompt phải là list.")
        if row.get("split") not in _SPLITS:
            raise ValueError("split không hợp lệ.")
        fingerprint = expr_fingerprint(row["expr"])
        checked.append((row, fingerprint, prompt_hash(row["prompt"])))

    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    checked.sort(key=lambda item: (
        item[0]["id"], priority[item[0]["split"]],
        json.dumps(item[0], ensure_ascii=False, sort_keys=True)))
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    result = {name: [] for name in _SPLITS}
    for row, fingerprint, digest in checked:
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        split = "heldout" if row["family"] in heldout else row["split"]
        if split not in ("train_pool", "dev", "heldout"):
            raise ValueError("split không hợp lệ.")
        result[split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if p in (0, 1) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    _plain_int(lo, "lo")
    _plain_int(hi, "hi")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _check_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài thỏa điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    chosen = []
    while len(chosen) < n:
        for family in sorted(queues):
            if queues[family] and len(chosen) < n:
                chosen.append(queues[family].pop(0))
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _check_passrates(passrates)
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise ValueError("ids phải là list không lặp.")
    if any(task_id not in by_id for task_id in ids):
        raise ValueError("ID thiếu trong passrates.")
    if not ids:
        zero_std_prob(0.5, G)
        return 0.0
    return sum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
