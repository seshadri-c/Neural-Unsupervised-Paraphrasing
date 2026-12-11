# Environment

Tested: Python 3.10, PyTorch 2.5.1 + CUDA 12.1 wheels, RTX 2080 Ti GPUs (11 GB), fp16 autocast.
NVIDIA GTX 1080 Ti is not usable for the pseudo-label step in practice (no fast fp16).

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m pytest -q tests          # CPU, ~3 s
```
Models (`facebook/bart-large`, `facebook/bart-base`) and datasets are downloaded from the Hugging Face hub at first use.
`pip freeze` of the tested environment: `docs/pip_freeze.txt`.
