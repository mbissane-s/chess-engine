# Chess engine

A small chess engine written from scratch in Python. The goal is to compare two judges inside the same engine: an evaluation written by hand, and one learned by a neural network.

Work in progress: for now the engine only counts material.

## How it works

`engine.py` looks a few moves ahead with minimax, skips useless branches with alpha-beta pruning, and tries captures and promotions first to prune more. The rules of chess come from [python-chess](https://python-chess.readthedocs.io/).

## Run it

```
pip install -r requirements.txt
python engine.py
```

This plays a quick game against random moves.
