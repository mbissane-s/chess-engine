"""Play both evaluations against Stockfish and against each other, and save every result."""

import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine

from engine import choose_move, handwritten, load_learned

STOCKFISH = "stockfish"
LEVELS = [1, 2, 3]  # Stockfish's "Skill Level" goes from 0 to 20
STOCKFISH_DEPTH = 5
ENGINE_DEPTH = 3
MAX_PLIES = 300  # longer games count as draws
RESULTS_DIR = Path(__file__).parent / "results"

EVALUATIONS = {"handwritten": handwritten, "learned": load_learned()}


def random_opening(seed):
    """Two random moves each, otherwise the games would look too much alike."""
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    return board


def describe(board, my_color):
    """Result of a finished game for the player who had `my_color`."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        result = "draw"
    else:
        result = "win" if outcome.winner == my_color else "loss"
    return {
        "color": "white" if my_color else "black",
        "result": result,
        "ending": outcome.termination.name.lower() if outcome else "too_long",
        "plies": board.ply(),
    }


def is_finished(board):
    return board.is_game_over(claim_draw=True) or board.ply() >= MAX_PLIES


def play_stockfish(job):
    name, level, seed, my_color = job
    board = random_opening(seed)
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as stockfish:
        stockfish.configure({"Skill Level": level})
        while not is_finished(board):
            if board.turn == my_color:
                move, _ = choose_move(board, ENGINE_DEPTH, EVALUATIONS[name])
            else:
                move = stockfish.play(board, chess.engine.Limit(depth=STOCKFISH_DEPTH)).move
            board.push(move)
    return {"evaluation": name, "level": level, "opening": seed, **describe(board, my_color)}


def play_head_to_head(job):
    """Learned against handwritten. The result is the one of the learned version."""
    seed, learned_color = job
    board = random_opening(seed)
    while not is_finished(board):
        name = "learned" if board.turn == learned_color else "handwritten"
        move, _ = choose_move(board, ENGINE_DEPTH, EVALUATIONS[name])
        board.push(move)
    return {"opening": seed, **describe(board, learned_color)}


def save(games, filename):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=games[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(games)


def show(title, games):
    results = [g["result"] for g in games]
    print(f"{title}: " + ", ".join(f"{results.count(r)} {r}" for r in ("win", "draw", "loss")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=40, help="games per Stockfish level")
    parser.add_argument("--head-to-head", type=int, default=100, help="games between the two evaluations")
    args = parser.parse_args()

    # each opening is played twice, once with each color
    stockfish_jobs = [
        (name, level, seed, color)
        for name in EVALUATIONS
        for level in LEVELS
        for seed in range(args.games // 2)
        for color in (chess.WHITE, chess.BLACK)
    ]
    head_to_head_jobs = [
        (seed, color) for seed in range(args.head_to_head // 2) for color in (chess.WHITE, chess.BLACK)
    ]
    with Pool(4) as pool:
        stockfish_games = pool.map(play_stockfish, stockfish_jobs, chunksize=1)
        head_to_head_games = pool.map(play_head_to_head, head_to_head_jobs, chunksize=1)

    save(stockfish_games, "stockfish.csv")
    save(head_to_head_games, "head_to_head.csv")

    for name in EVALUATIONS:
        for level in LEVELS:
            games = [g for g in stockfish_games if (g["evaluation"], g["level"]) == (name, level)]
            show(f"{name} vs Stockfish level {level}", games)
    show("learned vs handwritten", head_to_head_games)


if __name__ == "__main__":
    main()
