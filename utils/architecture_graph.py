from graphviz import Digraph

def save_architecture_diagram(
    model_type: str,
    out_path: str,
    *,
    lookback: int = 14,
    hidden_sizes=(64, 32),
    dropout: float = 0.1,
    rnn_hidden_size: int = 64,
    rnn_num_layers: int = 1,
    rnn_dropout: float = 0.0,
):
    g = Digraph(format="png")
    g.attr(rankdir="LR", fontsize="12")

    def node(name, label, color="lightgray"):
        g.node(
            name,
            label=label,
            shape="box",
            style="rounded,filled",
            fillcolor=color
        )

    mt = model_type.lower().strip()

    if mt == "mlp":
        node("inp", f"Input\nwindow={lookback}\nshape=({lookback},)")
    else:
        node("inp", f"Input sequence\nwindow={lookback}\nshape=({lookback}, 1)")

    if mt == "mlp":
        prev = "inp"
        in_f = lookback
        for i, h in enumerate(hidden_sizes, start=1):
            lbl = (
                f"Dense {i}\n"
                f"{in_f} → {h}\n"
                "ReLU\n"
                f"Dropout={dropout}"
            )
            node(f"h{i}", lbl)
            g.edge(prev, f"h{i}")
            prev = f"h{i}"
            in_f = h

        node("out", f"Dense (Output)\n{in_f} → 1", color="lightblue")
        g.edge(prev, "out")

    elif mt in ("lstm", "gru"):
        rnn_name = "LSTM" if mt == "lstm" else "GRU"
        eff_dropout = rnn_dropout if rnn_num_layers > 1 else 0.0

        node(
            "rnn",
            f"{rnn_name}\n"
            f"input_size=1\n"
            f"hidden_size={rnn_hidden_size}\n"
            f"num_layers={rnn_num_layers}\n"
            f"dropout={eff_dropout}"
        )
        node("fc", f"Linear (Output)\n{rnn_hidden_size} → 1", color="lightblue")

        g.edge("inp", "rnn")
        g.edge("rnn", "fc")

    else:
        node("mid", "Model", color="lightgray")
        node("out", "Output", color="lightblue")
        g.edge("inp", "mid")
        g.edge("mid", "out")

    g.render(out_path, cleanup=True)
