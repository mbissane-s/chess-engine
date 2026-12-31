"""Play against the engine in the browser: streamlit run app.py"""

import chess
import chess.svg
import streamlit as st

from engine import choose_move, handwritten, load_learned

JUDGES = {"Handwritten": handwritten, "Learned (neural network)": load_learned()}
SELECTED_COLOR = "#f2c14e"
TARGET_COLOR = "#8fbf6a"

# python-chess draws the board as an SVG image, this only tells Python which square was clicked
CLICKABLE_BOARD = """
export default function({ data, parentElement, setTriggerValue }) {
    const container = parentElement.querySelector(".board");
    container.innerHTML = data;
    container.onclick = (event) => {
        // the image is 390 wide: 8 squares of 45 and a margin of 15 for the coordinates
        const box = container.getBoundingClientRect();
        const column = Math.floor(((event.clientX - box.left) / box.width * 390 - 15) / 45);
        const row = Math.floor(((event.clientY - box.top) / box.height * 390 - 15) / 45);
        if (column >= 0 && column < 8 && row >= 0 && row < 8) {
            setTriggerValue("clicked", [column, row]);
        }
    };
}
"""
clickable_board = st.components.v2.component(
    "chess_board",
    html='<div class="board"></div>',
    css=".board { max-width: 560px; margin: auto; cursor: pointer; } .board svg { display: block; width: 100%; height: auto; }",
    js=CLICKABLE_BOARD,
)

state = st.session_state


def new_game():
    state.board = chess.Board()
    state.selected = None


def my_color():
    return chess.WHITE if state.color == "White" else chess.BLACK


def find_move(start, end):
    """The legal move between two squares, or None. Pawns always promote to a queen."""
    for promotion in (None, chess.QUEEN):
        move = chess.Move(start, end, promotion)
        if move in state.board.legal_moves:
            return move
    return None


def on_click():
    column, row = state.chess_board.clicked
    # the board is turned around when playing Black
    square = chess.square(column, 7 - row) if my_color() == chess.WHITE else chess.square(7 - column, row)
    if state.board.turn != my_color() or state.board.is_game_over(claim_draw=True):
        return

    if state.board.color_at(square) == my_color():
        state.selected = square
    elif state.selected is not None:
        move = find_move(state.selected, square)
        if move:
            state.board.push(move)
        state.selected = None


def draw_board():
    board = state.board
    colors = {}
    if state.selected is not None:
        colors = {move.to_square: TARGET_COLOR for move in board.legal_moves if move.from_square == state.selected}
        colors[state.selected] = SELECTED_COLOR
    svg = chess.svg.board(
        board,
        orientation=my_color(),
        lastmove=board.peek() if board.move_stack else None,
        check=board.king(board.turn) if board.is_check() else None,
        fill=colors,
    )
    clickable_board(data=svg, key="chess_board", on_clicked_change=on_click)


def result_message(outcome):
    if outcome.winner is None:
        return f"Draw ({outcome.termination.name.lower().replace('_', ' ')})."
    return "Checkmate, you win!" if outcome.winner == my_color() else "Checkmate, the engine wins."


st.set_page_config(page_title="Chess engine", page_icon="♟️")
if "board" not in state:
    new_game()

st.title("Play against my chess engine")
st.write(
    "Same engine, two judges: one follows rules I wrote by hand, the other is a small neural network "
    "trained on Lichess games. Click on a piece, then on a square."
)

with st.sidebar:
    st.radio("Your color", ["White", "Black"], key="color", on_change=new_game)
    judge = st.radio("The engine's judge", list(JUDGES))
    depth = st.slider("Half-moves ahead", 1, 3, 3, help="Higher is stronger but slower")
    st.button("New game", on_click=new_game, width="stretch")
    st.markdown("[Code on GitHub](https://github.com/mbissane-s/chess-engine)")

draw_board()

outcome = state.board.outcome(claim_draw=True)
if outcome:
    st.success(result_message(outcome))
elif state.board.turn != my_color():
    with st.spinner("Thinking..."):
        move, _ = choose_move(state.board.copy(), depth, JUDGES[judge])
    state.board.push(move)
    st.rerun()
else:
    st.caption("Your turn.")

if state.board.move_stack:
    st.text(chess.Board().variation_san(state.board.move_stack))
