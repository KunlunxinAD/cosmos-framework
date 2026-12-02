#!/usr/bin/env python3
"""CPU-only build of an exact-step LLaVA-OV plan and memory-mapped raw cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from cosmos_framework.configs.base.reasoner.experiment.llava_ov_vlm import (
    _resolve_local_llava_ov_parquet_files, get_llava_ov_streaming,
)
from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMProcessor
from cosmos_framework.configs.base.reasoner.experiment.llava_ov_batch_plan import (
    PLAN_VERSION, file_signature, processor_signature, sample_metadata,
    plan_step, summarize, validate_plan,
)
from cosmos_framework.data.generator.dataflow import IterableDistributor, PoolPackingBatcher
from cosmos_framework.data.generator.processors import build_processor


def row_digest(row):
    h = hashlib.sha256()
    h.update(row["image"]["bytes"] or b"")
    h.update(json.dumps(row["conversations"], sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


class StockLane(torch.utils.data.IterableDataset):
    def __init__(self, rank, processor, row_index, settings):
        self.rank, self.processor, self.row_index, self.settings = rank, processor, row_index, settings

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        ds = get_llava_ov_streaming("ai2d(gpt4v)", "train")
        raw = IterableDistributor(ds).stream(self.rank, 8, info.id, info.num_workers)
        def samples():
            for row in raw:
                key = row["id"]
                i, digest = self.row_index[key]
                if row_digest(row) != digest:
                    raise ValueError("Raw row content changed during streaming")
                sample = self.processor.process(row)
                meta = {"row": i, "id": key, **sample_metadata(sample)}
                yield {"input_ids": range(meta["length"]), "pixel_values": None, "meta": meta}
        for group in PoolPackingBatcher(**self.settings).batches(samples()):
            yield [s["meta"] for s in group]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["LLAVA_OV_DEFER_IMAGE_DECODE"] = "1"
    torch.set_num_threads(1)
    files = _resolve_local_llava_ov_parquet_files(os.environ["LLAVA_OV_LOCAL_DATA_DIR"], "ai2d(gpt4v)", "train")
    arrow = args.out / "raw.arrow"
    row_index = {}
    with pa.OSFile(str(arrow), "wb") as sink:
        schema = pq.ParquetFile(files[0]).schema_arrow
        with pa.ipc.new_file(sink, schema) as writer:
            for filename in files:
                for batch in pq.ParquetFile(filename).iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        if row["id"] in row_index:
                            raise ValueError("Nonunique dataset ID")
                        if row["image"] is None or len(row["conversations"] or []) < 2:
                            row_index[row["id"]] = (len(row_index), None)
                        else:
                            row_index[row["id"]] = (len(row_index), row_digest(row))
                    writer.write_batch(batch)
    print("RAW_CACHE", len(row_index), arrow.stat().st_size, flush=True)
    processor = VLMProcessor(build_processor(tokenizer_type=args.model, config_variant="hf"))
    settings = dict(max_batch_size=14, pool_size=128, max_tokens=131072, long_threshold=6400,
                    batching_strategy="prefer_closest", apply_long_sample_halving=True)
    lanes = []
    for rank in range(8):
        loader = torch.utils.data.DataLoader(StockLane(rank, processor, row_index, settings),
                                             num_workers=2, batch_size=None)
        groups = list(loader)
        print("RANK", rank, "steps", len(groups), "samples", sum(map(len, groups)), flush=True)
        lanes.append(groups)
    if len({len(x) for x in lanes}) != 1:
        raise ValueError("Ranks have different stock epoch step counts")
    stock = [list(x) for x in zip(*lanes)]
    planned = [plan_step(s, settings["max_tokens"], settings["long_threshold"]) for s in stock]
    coverage = validate_plan(stock, planned)
    metrics = {"stock": summarize(stock), "planned": summarize(planned),
               "raw_rows": len(row_index), "valid_rows": sum(v[1] is not None for v in row_index.values()),
               "unique_epoch_rows": coverage}
    print("METRICS", json.dumps(metrics), flush=True)
    index = {"version": PLAN_VERSION, "dp": 8, "workers": 2, "sources": [file_signature(f) for f in files],
             "processor": processor_signature(processor), "arrow_path": str(arrow.resolve()),
             "arrow_signature": file_signature(arrow), "batcher": settings,
             "stock": stock, "planned": planned, "metrics": metrics}
    temp = args.out / "index.json.tmp"
    temp.write_text(json.dumps(index, indent=2))
    temp.replace(args.out / "index.json")
    print("INDEX_READY", args.out / "index.json", flush=True)


if __name__ == "__main__":
    main()

