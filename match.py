"""Play the engine against Stockfish at low levels and save every result."""

import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine

from engine import choose_move

STOCKFISH = "stockfish"
LEVELS = [1, 2, 3]  # Stockfish's "Skill Level" goes from 0 to 20
STOCKFISH_DEPTH = 5
ENGINE_DEPTH = 3
MAX_PLIES = 300  # longer games count as draws


def random_opening(seed):
    """Two random moves each, otherwise the games would look too much alike."""
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    return board


def play_game(job):
    level, seed, engine_is_white = job
    board = random_opening(seed)
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as stockfish:
        stockfish.configure({"Skill Level": level})
        while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
            if board.turn == engine_is_white:
                move, _ = choose_move(board, ENGINE_DEPTH)
            else:
                move = stockfish.play(board, chess.engine.Limit(depth=STOCKFISH_DEPTH)).move
            board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        result = "draw"
    else:
        result = "win" if outcome.winner == engine_is_white else "loss"
    return {
        "level": level,
        "opening": seed,
        "color": "white" if engine_is_white else "black",
        "result": result,
        "ending": outcome.termination.name.lower() if outcome else "too_long",
        "plies": board.ply(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=40, help="games per level")
    parser.add_argument("--output", type=Path, default=Path("results/stockfish.csv"))
    args = parser.parse_args()

    # each opening is played twice, once with each color
    jobs = [
        (level, seed, engine_is_white)
        for level in LEVELS
        for seed in range(args.games // 2)
        for engine_is_white in (True, False)
    ]
    with Pool(4) as pool:
        games = pool.map(play_game, jobs, chunksize=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=games[0].keys())
        writer.writeheader()
        writer.writerows(games)

    for level in LEVELS:
        results = [g["result"] for g in games if g["level"] == level]
        counts = ", ".join(f"{results.count(r)} {r}" for r in ("win", "draw", "loss"))
        print(f"Stockfish level {level}: {counts}")


if __name__ == "__main__":
    main()
