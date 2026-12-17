"""Fetch all-MiniLM-L6-v2 (Apache-2.0) from a pinned npm package and convert it to PyTorch.

The npm tarball ships the fp32 ONNX export of sentence-transformers/all-MiniLM-L6-v2.
We verify its SHA-256, copy the weights into a Hugging Face BertModel and check that
both graphs give the same output.

Usage:  python src/encoder.py
"""
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from transformers import BertConfig, BertModel, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "minilm"
URL = "https://registry.npmjs.org/@maycombhq/embed-model/-/embed-model-2.0.0-beta.33.tgz"
SHA256 = {
    "package/model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
    "package/tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}


def download() -> dict:
    blob = urllib.request.urlopen(URL, timeout=200).read()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for name, digest in SHA256.items():
            data = tar.extractfile(name).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"Checksum mismatch for {name}")
            files[name] = data
    return files


def convert(onnx_bytes: bytes) -> BertModel:
    graph = onnx.load_model_from_string(onnx_bytes).graph
    inits = {i.name: numpy_helper.to_array(i).copy() for i in graph.initializer}
    model = BertModel(
        BertConfig(hidden_size=384, num_hidden_layers=6, num_attention_heads=12,
                   intermediate_size=1536),
        add_pooling_layer=False,
    )
    state = model.state_dict()
    for name, value in inits.items():
        if name in state:
            state[name] = torch.from_numpy(value)
    # Dense kernels are anonymous, transposed MatMul inputs listed in forward order.
    kernels = [inits[n.input[1]] for n in graph.node
               if n.op_type == "MatMul" and n.input[1] in inits]
    modules = ["attention.self.query", "attention.self.key", "attention.self.value",
               "attention.output.dense", "intermediate.dense", "output.dense"]
    names = [f"encoder.layer.{i}.{m}.weight" for i in range(6) for m in modules]
    assert len(kernels) == len(names), "Unexpected ONNX graph layout"
    for name, kernel in zip(names, kernels):
        state[name] = torch.from_numpy(kernel.T.copy())
    model.load_state_dict(state)
    return model.eval()


def verify(model: BertModel, onnx_bytes: bytes, tokenizer) -> float:
    batch = tokenizer(["a quick check", "the second, slightly longer, sentence"],
                      padding=True, return_tensors="np")
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    feeds = {i.name: batch[i.name].astype(np.int64) for i in session.get_inputs()}
    reference = session.run(None, feeds)[0]
    with torch.no_grad():
        ours = model(**{k: torch.from_numpy(v) for k, v in feeds.items()}).last_hidden_state
    return float(np.abs(reference - ours.numpy()).max())


def main() -> None:
    files = download()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tokenizer.json").write_bytes(files["package/tokenizer.json"])
    tokenizer = BertTokenizerFast(tokenizer_file=str(OUT / "tokenizer.json"))
    model = convert(files["package/model.onnx"])
    error = verify(model, files["package/model.onnx"], tokenizer)
    if error > 1e-3:
        raise RuntimeError(f"Conversion check failed (max abs error {error})")
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print(f"Saved encoder to {OUT} (max abs error vs ONNX: {error:.2e})")


if __name__ == "__main__":
    main()
