# Build specs for the parts not written yet

Each part's spec, moved here from its placeholder docstring. When a part is built, its docstring describes it and its section here can go.

## `src/nary/export.py`

```text
Export the CTC path to ONNX and quantize to int8 for CPU inference.

    python -m nary.export --ckpt last.ckpt --out nary-ocr-small.onnx
Dynamic width axis; opset 17; onnxruntime.quantization.quantize_dynamic for int8.
```

## `src/nary/infer.py`

```text
What users call: read Khmer text from line images on CPU.

    from nary.infer import read
    read(["line.png"])            # -> ["..."]
    $ nary line.png
```

## `scripts/bench_cpu.py`

```text
CPU speed of the exported ONNX model: ms per line at widths 256/512/1024, 1 and 4 threads.

    python scripts/bench_cpu.py --model nary-ocr-small-int8.onnx
```
