#!/usr/bin/env python3
"""Calibration and held-out token sets for a Muse Glimmer tokenizer.

Streams the pinned sources of a `sources-spec.json` (see `data/sources-spec.json`), renders
chat sources with the checkpoint's own chat template and packs fixed-length rows per slice.
Calibration and held-out rows come from different records of each source.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np


def simple_messages(record: dict) -> list[dict] | None:
    for key in ("messages", "conversations", "conversation"):
        raw = record.get(key)
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            out = []
            for m in raw:
                role = m.get("role") or {"human": "user", "gpt": "assistant"}.get(m.get("from", ""), m.get("from"))
                content = m.get("content", m.get("value"))
                if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content:
                    break
                out.append({"role": role, "content": content})
            while out and out[-1]["role"] != "assistant":
                out.pop()
            return out if len(out) >= 2 else None
    return None


def render(src: dict, record: dict, tok, bos: int) -> list[int] | None:
    fmt = src["format"]
    effort = src.get("reasoning_effort")
    effort = effort if effort in ("low", "medium", "high", "xhigh") else "low"
    if fmt == "text":
        text = record.get(src.get("text_field", "text"))
        if not isinstance(text, str) or len(text) < 200:
            return None
        return [bos] + tok.encode(text, add_special_tokens=False)
    if fmt == "instruction":
        prompt = record.get(src.get("prompt_field", "instruction"))
        extra = record.get("input") if "prompt_field" not in src else None
        answer = record.get(src.get("response_field", "output"))
        if not isinstance(prompt, str) or not isinstance(answer, str) or not prompt or not answer:
            return None
        if isinstance(extra, str) and extra.strip():
            prompt = prompt + "\n\n" + extra
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    else:
        messages = simple_messages(record)
        if messages is None:
            return None
    text = tok.apply_chat_template(messages, tokenize=False, reasoning_effort=effort)
    ids = tok.encode(text, add_special_tokens=False)
    return ids if ids and ids[0] == bos else [bos] + ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources-spec", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--calib", type=str, default="256x2048")
    ap.add_argument("--heldout", type=str, default="16x4096")
    ap.add_argument("--max-records", type=int, default=20000)
    ap.add_argument("--skip-records", type=int, default=0, help="records to skip at the start of every source")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    bos = tok.bos_token_id
    spec = json.loads(args.sources_spec.read_text())
    slices = list(spec["slices"])
    c_rows, c_len = (int(x) for x in args.calib.split("x"))
    h_rows, h_len = (int(x) for x in args.heldout.split("x"))
    by_slice: dict[str, list[dict]] = {s: [] for s in slices}
    for src in spec["sources"]:
        by_slice[src["slice"]].append(src)

    calib_tokens: dict[str, list[int]] = {s: [] for s in slices}
    held_tokens: dict[str, list[int]] = {s: [] for s in slices}
    report = []
    for s in slices:
        need_c = c_rows // len(slices) * c_len
        need_h = h_rows // len(slices) * h_len
        for src in by_slice[s]:
            share_c = need_c // len(by_slice[s]) + c_len
            share_h = need_h // len(by_slice[s]) + h_len
            t0 = time.time()
            ds = load_dataset(src["repo_id"], src.get("config"), split=src["split"], revision=src["revision"],
                              streaming=True)
            got_c = got_h = used = skipped = 0
            for record in itertools.islice(ds, args.skip_records, args.skip_records + args.max_records):
                try:
                    ids = render(src, record, tok, bos)
                except Exception:
                    ids = None
                if not ids or len(ids) < 64:
                    skipped += 1
                    continue
                used += 1
                if got_c < share_c:
                    ids = ids[:c_len]
                    calib_tokens[s].extend(ids)
                    got_c += len(ids)
                elif got_h < share_h:
                    ids = ids[:h_len]
                    held_tokens[s].extend(ids)
                    got_h += len(ids)
                else:
                    break
            report.append({"slice": s, "repo_id": src["repo_id"], "config": src.get("config"), "split": src["split"],
                           "revision": src["revision"], "format": src["format"], "records_used": used,
                           "records_skipped": skipped, "calib_tokens": got_c, "heldout_tokens": got_h,
                           "seconds": round(time.time() - t0, 1)})
            print(report[-1], flush=True)

    def pack(tokens: dict[str, list[int]], rows: int, length: int) -> tuple[np.ndarray, list[str]]:
        out, labels = [], []
        per = rows // len(slices)
        for s in slices:
            if len(tokens[s]) < per * length:
                raise SystemExit(f"slice {s}: {len(tokens[s])} tokens, need {per * length}")
            arr = np.asarray(tokens[s][: per * length], dtype=np.int32).reshape(per, length)
            out.append(arr)
            labels += [s] * per
        return np.concatenate(out), labels

    calib, calib_labels = pack(calib_tokens, c_rows, c_len)
    held, held_labels = pack(held_tokens, h_rows, h_len)

    window = 48
    seen = set()
    for row in calib:
        data = row.tobytes()
        for i in range(0, (len(row) - window) * 4 + 1, 4):
            seen.add(hash(data[i : i + window * 4]))
    overlap = []
    for row in held:
        data = row.tobytes()
        hits = sum(hash(data[i : i + window * 4]) in seen for i in range(0, (len(row) - window) * 4 + 1, 4))
        overlap.append(hits / (len(row) - window + 1))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / f"calib_{args.calib}.npy", calib)
    np.save(args.out_dir / f"heldout_{args.heldout}.npy", held)
    (args.out_dir / "heldout_labels.json").write_text(json.dumps(held_labels))
    manifest = {
        "tokenizer_dir": args.tokenizer_dir.name,
        "calib": {"shape": list(calib.shape), "sha256": hashlib.sha256(calib.tobytes()).hexdigest(),
                  "row_slices": calib_labels},
        "heldout": {"shape": list(held.shape), "sha256": hashlib.sha256(held.tobytes()).hexdigest(),
                    "row_slices": held_labels, "window48_overlap_with_calib_per_row": overlap},
        "sources": report,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", calib.shape, held.shape, "max overlap", max(overlap), flush=True)


if __name__ == "__main__":
    main()
