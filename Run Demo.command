#!/bin/zsh
set -e
cd "${0:A:h}"
if [[ -x .venv/bin/python ]]; then
  app_python="$PWD/.venv/bin/python"
elif [[ -x ../../work/venv/bin/python ]]; then
  app_python="$PWD/../../work/venv/bin/python"
else
  echo 'Set up Python 3.12 and the project environment using README.md first.'
  read -r 'reply?Press Enter to close.'
  exit 1
fi
if [[ -d ../../work/hf ]]; then
  export HF_HOME="$PWD/../../work/hf"
else
  export HF_HOME="$PWD/.cache/huggingface"
fi
exec "$app_python" -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --browser.gatherUsageStats false --server.port 8501

