"""Generate optional Phase 4 trial graphs in an external directory containing Phase 3 models."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx import helper, numpy_helper

from ep_probe import F16_KEEP32, _dce, _fold_constants, _to_f16, make_variant

MODELS = Path(__file__).resolve().parents[1] / "analyzer" / "models"


def convert(kind, temp):
    if kind == "siglip":
        src = MODELS / "siglip/siglip2_b16_image_int8.onnx"
        path = temp / "float.onnx"
        make_variant(str(src), str(path), "f32")
        model = onnx.load(path)
        weights = {w.name: w for w in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type != "Gemm":
                continue
            if any(a.name == "transB" and a.i for a in node.attribute):
                continue
            weight = weights.pop(node.input[1])
            weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight).T.copy(), weight.name))
            # The exported graph can include an explicit transB=0.
            attrs = [a for a in node.attribute if a.name != "transB"]
            del node.attribute[:]
            node.attribute.extend(attrs)
            node.attribute.append(helper.make_attribute("transB", 1))
        _to_f16(model)
    else:
        src = "quality/model.onnx" if kind == "quality" else "speciesnet/mdv5a.onnx"
        model = onnx.load(MODELS / src)
        for value in [*model.graph.input, *model.graph.output]:
            value.type.tensor_type.shape.dim[0].dim_value = 1
        _fold_constants(model)
        _dce(model)
        _to_f16(model, F16_KEEP32 | {"Resize", "Clip"})
    _dce(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("kind", choices=["detector", "quality", "siglip"])
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(MODELS.resolve()):
        parser.error("Keep experiments outside the bundled models")
    args.work.mkdir(exist_ok=True, parents=True)
    path = args.work / (args.kind + ".onnx")
    if path.exists():
        parser.error("Use a fresh model directory")
    with TemporaryDirectory(dir=args.work) as folder:
        temp = Path(folder)
        model = convert(args.kind, temp)
        target = temp / path.name
        onnx.save(model, target)
        onnx.checker.check_model(str(target))
        target.rename(path)


if __name__ == "__main__":
    main()
