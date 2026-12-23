from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

URL = (
    "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512"
    "/resolve/main/onnx/model_quantized.onnx"
)
SHA256 = "9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb"
DESTINATION = Path(__file__).resolve().parent / "models" / "segformer-ade20k.onnx"


def main():
    DESTINATION.parent.mkdir(exist_ok=True)
    if DESTINATION.is_file() and sha256(DESTINATION.read_bytes()).hexdigest() == SHA256:
        print(f"Verified existing model: {DESTINATION}")
        return

    with urlopen(URL, timeout=45) as response:
        data = response.read(6 * 1024 * 1024)
    if sha256(data).hexdigest() != SHA256:
        raise SystemExit("Model checksum mismatch. The downloaded file was not installed.")

    with NamedTemporaryFile(dir=DESTINATION.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(data)
    try:
        temporary.replace(DESTINATION)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified and saved model: {DESTINATION}")


if __name__ == "__main__":
    main()
