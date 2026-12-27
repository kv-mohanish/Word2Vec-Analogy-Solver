# Word Vector Analogy Lab
Interactive Streamlit demonstration of vector arithmetic: **A is to B as C is to D**, where D is nearest to B − A + C by cosine similarity.

## Run
Use Python 3.11.
```sh
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run dlproject.py
```
Start with the offline synthetic demo (no model downloads). Enter man, king, woman to see queen ranked first. Choose GloVe or actual Google News Word2Vec to explore learned embeddings; downloading them requires internet and sufficient RAM/disk. GloVe is a lighter alternative, not Word2Vec. Scores are similarities, not calibrated confidence. Word vectors may encode social biases.

## Test
`python -m unittest -v` tests formula, validation, ranking and exclusions without third-party dependencies. Pretrained network download is a separate optional path, not covered by offline tests.
