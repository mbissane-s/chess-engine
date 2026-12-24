"""A small chess engine: minimax with alpha-beta pruning and move ordering."""

import random

import chess
import chess.pgn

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


def material(board):
    """Material balance in centipawns, positive when the side to move is ahead."""
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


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
        return evaluate(board)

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


def choose_move(board, depth=3, evaluate=material):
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
