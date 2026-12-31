# Chess engine

A small chess engine written from scratch in Python. The goal is to compare two judges inside the same engine: an evaluation written by hand, and one learned by a neural network.

**[Play against it online](https://mbissane-chess-engine.streamlit.app)** and choose which judge you want to face. The page may take a moment to wake up.

[![A short game against the engine](assets/demo.gif)](https://mbissane-chess-engine.streamlit.app)

Spoiler: the network is better at guessing who will win, but the handwritten version plays better.

## How it works

`engine.py` looks a few moves ahead with minimax, skips useless branches with alpha-beta pruning, and tries captures and promotions first to prune more. The rules of chess come from [python-chess](https://python-chess.readthedocs.io/).

The handwritten evaluation adds up three things:

- **Material**: the value of each piece.
- **Position**: a bonus or penalty depending on the square, for example knights are better in the center. The king has a second table for the endgame.
- **King safety**: a small penalty for each missing pawn in front of the king.

The learned evaluation is a tiny neural network (49,345 parameters). It only sees where the pieces are, and learned to guess the winner from almost 1 million positions taken from Lichess games (another 109,405 were kept aside to test it). Everything is in `learned_evaluation.ipynb`.

| Guessing the winner on new games | Loss | Right winner |
|---|---|---|
| Handwritten | 0.581 | 67.6% |
| Learned | 0.567 | 69.1% |

## Results

Same engine, same depth (3 half-moves), only the judge changes. Each game starts with two random moves per side, and each opening is played once with each color.

**Learned against handwritten**, 100 games: 31 wins, 5 draws, 64 losses. The handwritten version is clearly stronger.

**Against Stockfish 19**, 40 games per level. Stockfish is limited to depth 5 and a low "Skill Level" (it goes from 0 to 20). The score counts half a point for a draw.

| Stockfish level | Handwritten (win / draw / loss) | Score | Learned (win / draw / loss) | Score |
|---|---|---|---|---|
| 1 | 24 / 5 / 11 | 66% | 19 / 7 / 14 | 56% |
| 2 | 21 / 5 / 14 | 59% | 14 / 12 / 14 | 50% |
| 3 | 14 / 6 / 20 | 42% | 6 / 7 / 27 | 24% |

![Score of both versions against Stockfish](results/comparison.png)

The gray lines are the 95% margins: with 40 games, luck still matters a lot. Every game is in `results/`.

## Observations

**Better at guessing, worse at playing.** The network guesses the winner of a real game more often than my rules, but it loses against them. It only learned who won, so it finds big pieces too cheap: once a side is winning, one more piece changes little. It has also rarely seen the strange positions that the engine meets while searching. This is my best explanation, I haven't tested it.

**Finishing the captures changed everything.** The first handwritten version only won 7 games out of 120 against Stockfish. It stopped after exactly 3 half-moves, even in the middle of a trade, so it thought that taking a protected pawn with the queen was a good deal. Now it finishes the captures before judging the position (this is called quiescence search), and it wins 59 games out of 120.

## Next steps

- **Test my explanation.** Train the same network on Stockfish's evaluations instead of the results of the games. A Stockfish score says how much a side is winning, not just who won in the end. If the network then values the big pieces correctly and beats the handwritten version, the training labels were the problem.
- **Show it stranger positions.** If better labels are not enough, add positions that the engine meets while searching, not only positions from real games.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

This opens a page where you can play against the engine and choose its judge.

To replay the matches, install Stockfish (`brew install stockfish` on a Mac) and run:

```
python match.py
```

This plays 340 games and takes about half an hour.

To train the network again, run `pip install -r requirements-training.txt`, then `learned_evaluation.ipynb` from top to bottom. The games (18 MB) are downloaded on first run and cached in `data/`.

## Credits

- Games: [Lichess open database](https://database.lichess.org/)
- Piece values and square tables: Tomasz Michniewski's [Simplified Evaluation Function](https://www.chessprogramming.org/Simplified_Evaluation_Function)
