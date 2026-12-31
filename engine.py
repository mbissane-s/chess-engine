"""A small chess engine: minimax with alpha-beta pruning and move ordering."""

import random
from pathlib import Path

import chess
import chess.pgn
import numpy as np

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # never captured, so its value doesn't matter
}
MATE = 100_000
INFINITY = 1_000_000

# Bonus for each square, in centipawns, seen from White's side (a8 is top left).
# Values from Tomasz Michniewski's "Simplified Evaluation Function".
PAWN_TABLE = [
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  25,  25,  10,   5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -20, -20,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
]
KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK_TABLE = [
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10,  10,  10,  10,  10,   5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      0,   0,   0,   5,   5,   0,   0,   0,
]
QUEEN_TABLE = [
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
]
# the king hides in the corner while there are many pieces...
KING_TABLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
]
# ...and walks to the center in the endgame
KING_ENDGAME_TABLE = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]
TABLES = {
    chess.PAWN: PAWN_TABLE,
    chess.KNIGHT: KNIGHT_TABLE,
    chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE,
    chess.QUEEN: QUEEN_TABLE,
    chess.KING: KING_TABLE,
}
ENDGAME_MATERIAL = 2600  # both sides together, pawns not counted
MISSING_SHIELD_PAWN = 15


def material(board):
    """Material balance in centipawns, positive when the side to move is ahead."""
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def king_shield(board, color):
    """Penalty for each file around the king without a pawn just in front of it."""
    king = board.king(color)
    file, rank = chess.square_file(king), chess.square_rank(king)
    forward = 1 if color == chess.WHITE else -1
    pawns = board.pieces(chess.PAWN, color)

    penalty = 0
    for f in range(max(file - 1, 0), min(file + 1, 7) + 1):
        # the pawn can be one or two squares ahead of the king
        ahead = [chess.square(f, r) for r in (rank + forward, rank + 2 * forward) if 0 <= r <= 7]
        if not any(square in pawns for square in ahead):
            penalty -= MISSING_SHIELD_PAWN
    return penalty


def handwritten(board):
    """Material + piece positions + king safety, for the side to move."""
    pieces = board.piece_map()
    big_pieces = sum(PIECE_VALUES[p.piece_type] for p in pieces.values() if p.piece_type != chess.PAWN)
    endgame = big_pieces <= ENDGAME_MATERIAL

    score = 0  # from White's side
    for square, piece in pieces.items():
        table = TABLES[piece.piece_type]
        if piece.piece_type == chess.KING and endgame:
            table = KING_ENDGAME_TABLE
        # tables start at a8 but python-chess starts at a1, so White's squares are flipped
        index = chess.square_mirror(square) if piece.color == chess.WHITE else square
        value = PIECE_VALUES[piece.piece_type] + table[index]
        score += value if piece.color == chess.WHITE else -value

    if not endgame:
        score += king_shield(board, chess.WHITE) - king_shield(board, chess.BLACK)
    return score if board.turn == chess.WHITE else -score


def piece_indices(board):
    """One number from 0 to 767 per piece: 12 kinds of pieces x 64 squares.

    The board is always seen from the side to move, so the network never has to
    learn the same thing twice, once for White and once for Black.
    """
    indices = []
    for square, piece in board.piece_map().items():
        if board.turn == chess.BLACK:
            square = chess.square_mirror(square)
        kind = piece.piece_type - 1 + (0 if piece.color == board.turn else 6)
        indices.append(64 * kind + square)
    return indices


def load_learned(path=Path(__file__).parent / "model.npz"):
    """The evaluation trained in learned_evaluation.ipynb, ready for choose_move."""
    model = np.load(path)
    pieces, bias = model["pieces"], model["bias"]
    output, output_bias = model["output"], float(model["output_bias"])
    scale = float(model["scale"])

    def learned(board):
        # plain numpy is much faster than PyTorch for one position at a time
        hidden = np.maximum(pieces[piece_indices(board)].sum(axis=0) + bias, 0)
        return scale * (float(hidden @ output) + output_bias)

    return learned


def move_priority(board, move):
    """Guess how good a move is without searching it."""
    priority = 0
    if board.is_capture(move):
        # en passant is the only capture where the target square is empty
        victim = board.piece_type_at(move.to_square) or chess.PAWN
        attacker = board.piece_type_at(move.from_square)
        # best captures first: a big piece taken by a small one
        priority += 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker]
    if move.promotion:
        priority += 10 * PIECE_VALUES[move.promotion]
    return priority


def ordered_moves(board):
    # alpha-beta cuts much more when the good moves come first
    return sorted(board.legal_moves, key=lambda m: move_priority(board, m), reverse=True)


def search_captures(board, alpha, beta, evaluate):
    """Finish the captures before judging, to never stop in the middle of a trade."""
    best = evaluate(board)  # nobody is forced to capture
    alpha = max(alpha, best)
    if alpha >= beta:
        return best
    captures = sorted(board.generate_legal_captures(), key=lambda m: move_priority(board, m), reverse=True)
    for move in captures:
        board.push(move)
        score = -search_captures(board, -beta, -alpha, evaluate)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def search(board, depth, alpha, beta, evaluate):
    """Score of the position for the side to move.

    This is minimax in its "negamax" form: a good score for my opponent is a bad
    one for me, so one function with a minus sign replaces the min and max cases.
    """
    if board.is_repetition(2) or board.is_insufficient_material():
        return 0

    moves = ordered_moves(board)
    if not moves:
        # adding depth makes the engine prefer the fastest mate
        return -MATE - depth if board.is_check() else 0
    if board.halfmove_clock >= 100:
        return 0
    if depth == 0:
        return search_captures(board, alpha, beta, evaluate)

    best = -INFINITY
    for move in moves:
        board.push(move)
        score = -search(board, depth - 1, -beta, -alpha, evaluate)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break  # the opponent already has a better option, they won't let us get here
    return best


def choose_move(board, depth=3, evaluate=handwritten):
    """Best move and its score. `evaluate` is the judge, so it can be swapped later."""
    best_move, best_score = None, -INFINITY
    for move in ordered_moves(board):
        board.push(move)
        score = -search(board, depth - 1, -INFINITY, -best_score, evaluate)
        board.pop()
        if score > best_score:
            best_move, best_score = move, score
    return best_move, best_score


def main():
    # quick demo: the engine (White) against random moves
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        if board.turn == chess.WHITE:
            move, _ = choose_move(board)
        else:
            move = random.choice(list(board.legal_moves))
        board.push(move)

    print(board)
    print()
    print(chess.pgn.Game.from_board(board).mainline_moves())
    print("Result:", board.result(claim_draw=True))


if __name__ == "__main__":
    main()
