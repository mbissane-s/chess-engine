# Chess engine

A small chess engine written from scratch in Python. The goal is to compare two judges inside the same engine: an evaluation written by hand, and one learned by a neural network.

Work in progress: the handwritten evaluation is done, the learned one comes next.

## How it works

`engine.py` looks a few moves ahead with minimax, skips useless branches with alpha-beta pruning, and tries captures and promotions first to prune more. The rules of chess come from [python-chess](https://python-chess.readthedocs.io/).

The handwritten evaluation adds up three things:

- **Material**: the value of each piece.
- **Position**: a bonus or penalty depending on the square, for example knights are better in the center. The king has a second table for the endgame.
- **King safety**: a small penalty for each missing pawn in front of the king.

## Results against Stockfish

40 games per level. Each game starts with two random moves per side, and each opening is played once with each color. My engine looks 3 half-moves ahead, Stockfish 19 is limited to depth 5 and a low "Skill Level" (it goes from 0 to 20).

| Stockfish level | Wins | Draws | Losses |
|---|---|---|---|
| 1 | 24 | 5 | 11 |
| 2 | 21 | 5 | 14 |
| 3 | 14 | 6 | 20 |

Every game is in `results/stockfish.csv`.

The first version only won 7 games out of 120. It stopped after exactly 3 half-moves, even in the middle of a trade, so it thought that taking a protected pawn with the queen was a good deal. Now it finishes the captures before judging the position (this is called quiescence search), and it wins 59 games out of 120.

## Run it

```
pip install -r requirements.txt
python engine.py
```

This plays a quick game against random moves.

To replay the matches, install Stockfish (`brew install stockfish` on a Mac) and run:

```
python match.py
```

## Credits

- Piece values and square tables: Tomasz Michniewski's [Simplified Evaluation Function](https://www.chessprogramming.org/Simplified_Evaluation_Function)
