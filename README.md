# Licon Live Talk

This repository provides the inference runtime for the Licon Live Talk model project hosted on Hugging Face.

**Hugging Face model:** [LiconStudio/Licon-Live-Talk](https://huggingface.co/LiconStudio/Licon-Live-Talk)

## Requirements

- Linux x86_64
- Python 3.11
- NVIDIA driver compatible with CUDA 12.6
- At least 100 GB of free disk space
- `git` and `uv`

## 1. Clone the Repository

```bash
git clone https://github.com/liconstudio/Licon-Live-Talk.git
cd Licon-Live-Talk
```

Install `uv` if it is not already available:

```bash
python3 -m pip install --user uv
```

## 2. Install the Environment

```bash
bash setup.sh
```

## 3. Download the Model Files

Download the four model directories from Hugging Face into the repository root:

```bash
.venv/bin/hf download \
  LiconStudio/Licon-Live-Talk \
  generator/ runtime/ gemma/ qwen/ \
  --local-dir .
```

After downloading, the repository root must contain `generator/`, `runtime/`, `gemma/`, and `qwen/`.

## 4. Start the Server

```bash
bash run.sh
```

Open `http://localhost:7861` in a browser when running locally.

For a remote server, bind to localhost and create an SSH tunnel:

```bash
# On the server
LICON_HOST=127.0.0.1 bash run.sh


Then open `http://127.0.0.1:7861`. Set `LICON_PORT` or `CUDA_VISIBLE_DEVICES` before launch when needed.

## Basic Use

1. Open the web interface.
2. Select a PNG, JPEG, or WebP reference image (up to 10 MiB) and start the session.
3. Enter a message to drive the next generated segment.
4. Click **Stop** in the web interface when finished.
