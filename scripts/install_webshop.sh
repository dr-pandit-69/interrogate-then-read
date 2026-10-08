#!/bin/bash
set -x
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd $ITR
uv venv -q --python 3.8 envs/webshop
P=envs/webshop/bin/python
uv pip install --python $P "Flask==2.1.2" "Werkzeug==2.1.2" "beautifulsoup4==4.11.1" "cleantext==1.1.4" "numpy==1.22.4" \
   "rank_bm25==0.2.2" "rich==12.4.4" "spacy==3.3.0" "thefuzz==0.19.0" "tqdm==4.64.0" "requests==2.27.1" "PyYAML==6.0" \
   "python-Levenshtein" "pyjnius" "Cython" "scipy" "pandas==1.4.2" "scikit-learn==1.1.1" "gunicorn" "orjson" "ijson"
uv pip install --python $P --no-deps "pyserini==0.17.0"
uv pip install --python $P "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0-py3-none-any.whl"
echo "EXIT=$?"
$P -c "import flask, spacy, pyserini, thefuzz, cleantext; spacy.load('en_core_web_sm'); print('webshop venv ok', spacy.__version__)"
