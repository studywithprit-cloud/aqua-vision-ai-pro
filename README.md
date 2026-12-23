# AquaVision Pro

Select a landscape image and inspect the pixels assigned to water-related classes by a pretrained segmentation model.

**FastAPI · ONNX · SegFormer**

## How it works

The model fetcher retrieves a quantized ONNX file. The API runs inference, groups the relevant labels and returns a mask for visual inspection.

| Input photograph | Predicted water mask |
|---|---|
| ![Lake McDonald](examples/lake-mcdonald.jpg) | ![Water mask](examples/lake-mcdonald-mask.png) |

## Run locally

Use an activated Python environment. `fetch_model.py` downloads the model to `models/segformer-ade20k.onnx`. Review the model terms before redistribution.

```powershell
python -m pip install -r requirements.txt
python fetch_model.py
python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
```

## What to check

Open the local server and select `examples/lake-mcdonald.jpg`. Compare the shoreline with `examples/lake-mcdonald-mask.png`. The API also accepts images through `POST /predict`.

## Scope and limitations

Labels describe visual appearance. The model cannot detect contamination. Keep weights and generated outputs out of version control.

## Model and image credits

- Lake photograph courtesy of the [US National Park Service, via Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Glacier_lake_mcdonald.jpg).
- [NVIDIA SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) and [Xenova's ONNX export](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512).
