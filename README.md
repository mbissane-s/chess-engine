# Chess engine

A small chess engine written from scratch in Python. The goal is to compare two judges inside the same engine: an evaluation written by hand, and one learned by a neural network.

Work in progress: the handwritten evaluation is done, the learned one comes next.

## How it works

`engine.py` looks a few moves ahead with minimax, skips useless branches with alpha-beta pruning, and tries captures and promotions first to prune more. The rules of chess come from [python-chess](https://python-chess.readthedocs.io/).

The handwritten evaluation adds up three things:

- **Material**: the value of each piece.
- **Position**: a bonus or penalty depending on the square, for example knights are better in the center. The king has a second table for the endgame.
- **King safety**: a small penalty for each missing pawn in front of the king.

## Run it

```
pip install -r requirements.txt
python engine.py
```

This plays a quick game against random moves.

## Credits

- Piece values and square tables: Tomasz Michniewski's [Simplified Evaluation Function](https://www.chessprogramming.org/Simplified_Evaluation_Function)
