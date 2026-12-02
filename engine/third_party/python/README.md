# Bundled Python packages

Copies used only when the Python that runs illama does not have these packages installed (an installed copy is
preferred: this folder is appended to `sys.path`, not prepended). They are needed by the native model path
(`tools/v41/cluster/model_frontend.py`: chat templates, `model_tokenizer.py`: pre-tokenizer patterns).

| Package | Version | License | Note |
| --- | --- | --- | --- |
| jinja2 | 3.1.6 | BSD-3-Clause | pure Python |
| markupsafe | 2.1.5 | BSD-3-Clause | the compiled speedups need CPython 3.11; otherwise its pure-Python fallback is used |
| regex | 2026.5.9 | Apache-2.0 AND CNRI-Python | compiled for CPython 3.11, Windows x64 only |

Copied from the CPython 3.11 site-packages on 8AD455; license texts are in `licenses/`.
