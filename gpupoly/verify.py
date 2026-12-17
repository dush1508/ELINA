"""Certify the first N test images of MNIST/CIFAR10 against an L-inf ball with GPUPoly.

Usage: env/bin/python verify.py NET.onnx [NET.onnx ...] [--eps 0.01] [-n 100]
"""
import argparse
import gc
import os
import pickle
import sys
import time

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_interface"))
from onnx2gpupoly import onnx2gpupoly  # noqa: E402

DATA = os.path.join(HERE, "..", "..", "constraintflow-gpu")


def load_dataset(input_size):
    if input_size == 784:
        raw = os.path.join(DATA, "MNIST", "raw")
        x = np.fromfile(f"{raw}/t10k-images-idx3-ubyte", np.uint8, offset=16).reshape(-1, 1, 28, 28)
        y = np.fromfile(f"{raw}/t10k-labels-idx1-ubyte", np.uint8, offset=8)
    elif input_size == 3072:
        with open(os.path.join(DATA, "cifar-10-batches-py", "test_batch"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x, y = d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
    else:
        raise ValueError(f"Unknown input size {input_size}")
    return x / 255.0, y


def strip_normalization(graph):
    """onnx2gpupoly has no Sub/Div/Mul on activations, so remove the leading input-normalization
    nodes and return (a, b) such that the network sees a * x + b."""
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    consts.update({n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node if n.op_type == "Constant"})
    inp = next(i.name for i in graph.input if i.name not in consts)
    a, b, cur = 1.0, 0.0, inp
    while True:
        users = [n for n in graph.node if cur in n.input]
        if len(users) != 1 or users[0].op_type not in ("Sub", "Div", "Mul") or users[0].input[1] not in consts:
            break
        node = users[0]
        c = consts[node.input[1]].astype(np.float64)
        c = c.reshape(-1, 1, 1) if c.size > 1 else c.reshape(())  # per-channel over (C, H, W)
        if node.op_type == "Sub":
            b = b - c
        elif node.op_type == "Div":
            a, b = a / c, b / c
        else:
            a, b = a * c, b * c
        graph.node.remove(node)
        cur = node.output[0]
    for n in graph.node:
        for k, name in enumerate(n.input):
            if name == cur:
                n.input[k] = inp
    return a, b


def verify(path, eps, n):
    graph = onnx.load(path).graph
    a, b = strip_normalization(graph)
    nn = onnx2gpupoly(graph)
    x, y = load_dataset(nn.input_size)
    x, y = x[:n], y[:n]
    norm = lambda v: (a * v + b).astype(np.float32)

    correct = [i for i in range(n) if nn.test(norm(x[i]), norm(x[i]), int(y[i]), False) > 0]
    lo, hi = norm(np.clip(x - eps, 0, 1)), norm(np.clip(x + eps, 0, 1))
    start = time.perf_counter()
    certified = sum(nn.test(lo[i], hi[i], int(y[i]), True) > 0 for i in correct)
    elapsed = time.perf_counter() - start
    nn.clean()
    ms = elapsed / max(len(correct), 1) * 1000
    print(f"{os.path.basename(path)}: correct {len(correct)}/{n}, certified {certified}/{n}, {ms:.2f} ms/image", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("networks", nargs="+")
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("-n", type=int, default=100)
    args = p.parse_args()
    for net in args.networks:
        try:
            verify(net, args.eps, args.n)
        except Exception as e:
            print(f"{os.path.basename(net)}: FAILED ({type(e).__name__}: {e})", flush=True)
        gc.collect()  # a failed load leaves its Network on the GPU until collected
