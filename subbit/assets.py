"""Fetch only the files required by a specific experiment."""
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

POLICY = "lerobot/smolvla_libero"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA = "lerobot/libero"
PINS = {
    POLICY: "1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
    VLM: "4cde9d208e19519c36917aa170fffc7e381aa0ad",
    DATA: "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
}
SHA = "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
STATS = "policy_preprocessor_step_5_normalizer_processor.safetensors"
META = "meta/episodes/chunk-000/file-000.parquet"


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**22), b''):
            h.update(block)
    return h.hexdigest()


def fetch(root, repo, names):
    from huggingface_hub import hf_hub_download
    dst = Path(root) / repo.split("/")[-1]

    def download(name):
        if not (dst / name).is_file():
            hf_hub_download(repo_id=repo, filename=name, revision=PINS[repo],
                            repo_type="dataset" if repo == DATA else "model", local_dir=dst)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, sorted(set(names))))
    return dst


def checkpoint(root):
    file = fetch(root, POLICY, ['model.safetensors']) / 'model.safetensors'
    if digest(file) != SHA:
        raise ValueError(f"Checkpoint SHA-256 mismatch. Clear {file} and retry.")
    return file


def auxiliary(root):
    model = fetch(root, POLICY, ['config.json', STATS, 'policy_preprocessor.json'])
    processor = fetch(root, VLM, ['added_tokens.json', 'chat_template.json', 'config.json',
        'merges.txt', 'preprocessor_config.json', 'processor_config.json', 'special_tokens_map.json',
        'tokenizer.json', 'tokenizer_config.json', 'vocab.json'])
    return model, processor
