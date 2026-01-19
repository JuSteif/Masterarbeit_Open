from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="hunflair/hunflair2-ner",
    local_dir="./hunflair2-ner",
    local_dir_use_symlinks=False
)
