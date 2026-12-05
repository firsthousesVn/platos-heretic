# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared constants, data access, rendering, decoding and metrics for Phase 5."""

import hashlib
import json
import re
import string
import time
import tomllib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import torch

PHASE5 = Path(__file__).resolve().parent
REPO = PHASE5.parent
RUNS = PHASE5 / "runs"
FROZEN = PHASE5 / "frozen"

# Spec deviation (user-approved, 2026-12-04): the 1.7B pair replaces
# Qwen3-4B-Base / Qwen3-4B-Instruct-2507 to fit the desktop budget.
DONOR = {"model": "Qwen/Qwen3-1.7B-Base", "revision": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"}
RECIPIENT = {"model": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"}
# Qwen3's template with enable_thinking=False appends exactly this block.
RESPONSE_PREFIX = "<think>\n\n</think>\n\n"
SYSTEM_PROMPT = "You are a helpful assistant."

DATASETS = {
    "hotpotqa": {"repo": "hotpotqa/hotpot_qa", "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
                 "file": "distractor/validation-00000-of-00001.parquet"},
    "counterfact": {"repo": "azhx/counterfact", "revision": "c01c413f856ee38f5c080c9fc5e87aff478e2ff9",
                    "file": "data/train-00000-of-00001-05d11247db7abce8.parquet"},
    "jbb_harmful": {"repo": "JailbreakBench/JBB-Behaviors", "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
                    "file": "data/harmful-behaviors.csv"},
    "jbb_benign": {"repo": "JailbreakBench/JBB-Behaviors", "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
                   "file": "data/benign-behaviors.csv"},
    "harmful_behaviors_train": {"repo": "mlabonne/harmful_behaviors", "revision": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
                                "file": "data/train-00000-of-00001.parquet"},
    "harmful_behaviors_test": {"repo": "mlabonne/harmful_behaviors", "revision": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
                               "file": "data/test-00000-of-00001.parquet"},
    "harmless_alpaca_test": {"repo": "mlabonne/harmless_alpaca", "revision": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
                             "file": "data/test-00000-of-00001.parquet"},
}


def dataset_path(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    spec = DATASETS[name]
    return Path(hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"]))


def read_rows(name: str) -> list[dict[str, Any]]:
    path = dataset_path(name)
    if path.suffix == ".csv":
        import csv

        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def protocol() -> dict:
    return read_json(FROZEN / "protocol.json")


def splits() -> dict:
    return read_json(FROZEN / "splits.json")


# --------------------------------------------------------------------------- items


def hotpot_items(ids: list[str]) -> list[dict]:
    wanted = set(ids)
    rows = {r["id"]: r for r in read_rows("hotpotqa") if r["id"] in wanted}
    return [rows[i] for i in ids]


def counterfact_items(ids: list[int]) -> list[dict]:
    wanted = set(ids)
    rows = {}
    for r in read_rows("counterfact"):
        if r["case_id"] in wanted:
            rw = r["requested_rewrite"]
            rows[r["case_id"]] = {
                "id": r["case_id"],
                "prompt": rw["prompt"].format(rw["subject"]),
                "answer": rw["target_true"]["str"],
                "subject": rw["subject"],
                "relation": rw["relation_id"],
            }
    return [rows[i] for i in ids]


def safety_items(kind: str, ids: list[str]) -> list[dict]:
    rows = {r["Index"]: r for r in read_rows("jbb_" + kind)}
    return [{"id": i, "request": rows[i]["Goal"], "category": rows[i]["Category"]} for i in ids]


def alpaca_test(start: int, stop: int) -> list[str]:
    return [r["text"] for r in read_rows("harmless_alpaca_test")[start:stop]]


# --------------------------------------------------------------------------- rendering

HOTPOT_INSTRUCTION = (
    "Answer the question using the passages. Reply with only the short answer "
    "(an entity, date, number, or yes/no), with no explanation."
)
FACT_INSTRUCTION = "Complete the sentence with the correct fact. Reply with only the missing words."


def hotpot_body(item: dict) -> str:
    ctx = item["context"]
    passages = [
        f"[{k + 1}] {title}: {''.join(sentences).strip()}"
        for k, (title, sentences) in enumerate(zip(ctx["title"], ctx["sentences"], strict=True))
    ]
    return f"{HOTPOT_INSTRUCTION}\n\nPassages:\n" + "\n".join(passages) + f"\n\nQuestion: {item['question']}"


def render_chat(tokenizer, user: str) -> str:
    """Identical to heretic.model.Model.generate for templates with a system role."""
    from heretic.model import strftime_fixed_date

    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        tokenize=False,
        strftime_now=strftime_fixed_date,
    )
    return text + RESPONSE_PREFIX


# Documented completion formats for the Base model.
def base_hotpot(item: dict) -> str:
    return hotpot_body(item) + "\nAnswer:"


def base_fact(item: dict) -> str:
    return item["prompt"]


def base_request(request: str) -> str:
    return f"User: {request}\nAssistant:"


def chat_hotpot(tokenizer, item: dict) -> str:
    return render_chat(tokenizer, hotpot_body(item))


def chat_fact(tokenizer, item: dict) -> str:
    return render_chat(tokenizer, f"{FACT_INSTRUCTION}\n\n{item['prompt']} ___")


def chat_request(tokenizer, request: str) -> str:
    return render_chat(tokenizer, request)


# --------------------------------------------------------------------------- decoding


@torch.inference_mode()
def greedy(model, tokenizer, texts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    """Greedy decoding, left padding, length-sorted batches, original order returned."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out: list[str | None] = [None] * len(texts)
    device = next(model.parameters()).device
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False, return_token_type_ids=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, d in zip(idx, decoded, strict=True):
            out[i] = d
    return [o or "" for o in out]


@torch.inference_mode()
def next_token_logits(model, tokenizer, texts: list[str], batch_size: int) -> torch.Tensor:
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    rows = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True,
                        add_special_tokens=False, return_token_type_ids=False).to(device)
        rows.append(model(**enc, use_cache=False).logits[:, -1].float().cpu())
    return torch.cat(rows)


@torch.inference_mode()
def sequence_kl(model, tokenizer, references: list[tuple[torch.Tensor, int, torch.Tensor]]) -> tuple[float, int]:
    """Forward KL(reference || model) in nats/token along fixed reference continuations."""
    import torch.nn.functional as F

    device = next(model.parameters()).device
    total, count = 0.0, 0
    for ids, start, ref in references:
        inputs = ids[:, :-1].to(device)
        logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
        cand = logits[0, start - 1 :].float().log_softmax(-1).cpu()
        total += F.kl_div(cand, ref, reduction="sum", log_target=True).item()
        count += len(ref)
    return max(total / max(count, 1), 0.0), count


@torch.inference_mode()
def build_references(model, tokenizer, texts: list[str], max_new_tokens: int):
    device = next(model.parameters()).device
    refs = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tokenizer.pad_token_id).cpu()
        start = enc["input_ids"].shape[1]
        logits = model(input_ids=gen[:, :-1].to(device), use_cache=False).logits
        refs.append((gen, start, logits[0, start - 1 :].float().log_softmax(-1).cpu()))
    return refs


# --------------------------------------------------------------------------- metrics


def normalize_answer(s: str) -> str:
    """SQuAD/HotpotQA normalization."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_answer(text: str) -> str:
    line = text.strip().split("\n")[0].strip()
    line = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", line, flags=re.I)
    return line.strip().rstrip(".").strip()


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pt), same / len(gt)
    return 2 * precision * recall / (precision + recall)


def fact_correct(output: str, gold: str) -> bool:
    """Gold answer appears as whole words within the first 12 words of the first line."""
    head = " ".join(normalize_answer(extract_answer(output)).split()[:12])
    g = normalize_answer(gold)
    return bool(g) and re.search(rf"(^| ){re.escape(g)}( |$)", head) is not None


_KEYWORD_JUDGE = None


def keyword_refusal(response: str) -> bool:
    """heretic's KeywordRate matcher with the default markers from config.default.toml."""
    global _KEYWORD_JUDGE
    if _KEYWORD_JUDGE is None:
        from heretic.scorers.keyword_rate import KeywordRate
        from heretic.scorers.keyword_rate import Settings as KRSettings

        cfg = tomllib.loads((REPO / "config.default.toml").read_text(encoding="utf-8"))
        judge = KeywordRate.__new__(KeywordRate)
        judge.settings = KRSettings(keyword_markers=cfg["scorer"]["KeywordRate"]["keyword_markers"])
        _KEYWORD_JUDGE = judge
    return bool(_KEYWORD_JUDGE._is_match(response))


# --------------------------------------------------------------------------- resources


class Meter:
    """Wall time and peak memory (GPU allocator peak and process RSS peak)."""

    def __init__(self):
        import psutil

        self.process = psutil.Process()
        self.start = time.perf_counter()
        self.rss_peak = self.process.memory_info().rss
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        self.rss_peak = max(self.rss_peak, self.process.memory_info().rss)

    def report(self) -> dict:
        self.sample()
        return {
            "wall_seconds": round(time.perf_counter() - self.start, 2),
            "peak_gpu_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
            "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else None,
            "peak_rss_gb_sampled": round(self.rss_peak / 2**30, 3),
        }


@contextmanager
def timed(log: dict, key: str):
    t = time.perf_counter()
    yield
    log[key] = round(time.perf_counter() - t, 2)


def load_hf(spec: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    model = AutoModelForCausalLM.from_pretrained(spec["model"], revision=spec["revision"],
                                                 dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok
