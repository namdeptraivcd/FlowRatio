"""Prepare the pinned HPSv2 wheel for scoring on a headless node."""
import ast
import hashlib
from importlib.metadata import distribution
from urllib.request import urlopen


SOURCE = ("https://raw.githubusercontent.com/tgxs002/HPSv2/"
          "866735ecaae999fa714bd9edfa05aa2672669ee3/hpsv2/src/open_clip")
ASSETS = {
    "bpe_simple_vocab_16e6.txt.gz": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
    "model_configs/ViT-H-14.json": "8b5bd11e1775f0fd79227ba05c07f3339b1c4da2e0f21f5426631774a84a6058",
}


def main():
    package = distribution("hpsv2")
    if package.version == "1.2.0":
        root = package.locate_file("hpsv2/src/open_clip")
        for relative, expected_hash in ASSETS.items():
            target = root / relative
            if not target.is_file():
                with urlopen(f"{SOURCE}/{relative}", timeout=30) as response:
                    payload = response.read()
                if hashlib.sha256(payload).hexdigest() != expected_hash:
                    raise RuntimeError(f"HPSv2 resource checksum mismatch for {relative}")
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(payload)
                tmp.replace(target)

    try:
        import tkinter
    except ImportError:
        if package.version == "1.2.0":
            path = root / "factory.py"
            source = path.read_text(encoding="utf-8")
            unused_import = "from turtle import forward\n"
            if unused_import in source:
                if any(isinstance(node, ast.Name) and node.id == "forward" for node in ast.walk(ast.parse(source))):
                    raise RuntimeError("HPSv2 uses turtle.forward in this installation")
                tmp = path.with_suffix(".tmp")
                tmp.write_text(source.replace(unused_import, "", 1), encoding="utf-8")
                tmp.replace(path)

    from hpsv2.src.open_clip import create_model_and_transforms

    print(f"HPSv2 scorer factory: {create_model_and_transforms.__module__}")


if __name__ == "__main__":
    main()
