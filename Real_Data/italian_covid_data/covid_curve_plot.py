# The epidemic curve of Lombardia with the changes and estimates.

# The annotated parameters are the estimated ones, in the order beta_A, q_I, q_R, then the
# constant rates; the initial probabilities are the initial distribution pi_0, not the code's
# stick-breaking p_0*, as in the paper. A dashed line is drawn through the last day of the old parameters,
# data.iloc[tau - 1]. Needs plotly and kaleido 1.x with Google Chrome

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import plotly.express as px

HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = HERE
import epic.model
sys.modules.setdefault("model", epic.model)  # the pickles in results/ store SEIRAH objects of the former top-level module "model"


PAPER_THRESHOLD = 100  # the threshold of the paper's figures


def plot_epidemic_curve_with_changes(data, changes, final_params):
    # A changepoint tau is the last observation before the change: theta_t is pre-change for t <= tau in
    # the paper's 1-based time, i.e. rows 0, ..., tau - 1 (choose_param in model.py). The parameters jump
    # right after row tau - 1, so the segments start at the first observation and at rows tau - 1
    changes = changes.numpy() if hasattr(changes, "numpy") else np.array(changes)
    starts = [data['data'][0]] + [data['data'][change - 1] for change in changes]
    ends = starts[1:] + [data['data'].iloc[-1]]
    # The first segment (24 February to 9 March) is barely wider than its parameter text, so the date
    # axis starts three days before the first observation to give the text room between the y-axis
    # labels and the first dashed line
    x_min = starts[0] - pd.Timedelta(days=3)

    fig = px.line(
        data_frame=data,
        x='data',
        y=['totale_positivi', 'dimessi_guariti', 'deceduti'],
        labels={'data': 'Date', 'value': 'Individuals'}
    )
    # English series names, as in the caption of fig:covid
    series_names = {'totale_positivi': 'Active cases', 'dimessi_guariti': 'Recoveries and discharges',
                    'deceduti': 'Deaths'}
    fig.for_each_trace(lambda trace: trace.update(name=series_names[trace.name]))

    # Add vertical lines for change points, through the last observation before each change
    for i, (start, end) in enumerate(zip(starts, ends)):
        if i > 0:
            fig.add_vline(x=start, line_color='red', line_width=2, line_dash='dash')

        # Add text annotations for parameters between change points, centred in each segment; the
        # first segment is taken from the start of the date axis
        left = x_min if i == 0 else start
        mid_point = left + (end - left) / 2

        # Annotate the entries of final_params, in its order and under its key; a parameter that
        # changes is an array with one value per segment. The constant parameters are given in the
        # first segment only, so that the text of a short segment (10 to 17 March) fits into it
        param_values = []
        for label, val in final_params.items():
            changes_value = isinstance(val, (np.ndarray, list))
            if i > 0 and not changes_value:
                continue
            v = val[i] if changes_value else val
            param_values.append(f"{label}: {v:.3g}")
        text = "<br>".join(param_values)

        fig.add_annotation(
            x=mid_point,
            y=max(data['dimessi_guariti']) * 1.1,
            yanchor="top",
            text=text,
            showarrow=False,
            font=dict(size=11, color="black"),
            align="left",
            # the text of a short segment (10 to 17 March) is about as wide as the segment; the
            # background keeps the dashed lines from running through it
            bgcolor="rgba(255, 255, 255, 0.85)" if end - left < pd.Timedelta(days=14) else None,
            borderpad=1
        )

    fig.update_xaxes(range=[x_min, ends[-1]])

    # Apply ggplot-like style
    fig.update_layout(
        template='plotly_white',  # ggplot2-style theme
            legend=dict(
            title_text="",       # no legend title
            orientation="h",     # horizontal legend
            yanchor="bottom",
            y=1.02,              # place legend slightly above plot
            xanchor="center",
            x=0.5                # center it horizontally
        )
    )
    return fig


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description = "Draw the epidemic curve with the changes and estimates of one detection fit.")
    parser.add_argument("--threshold", type = float, required = True)
    args = parser.parse_args()

    # Lombardia, 24 February to 31 July 2020
    region_df = pd.read_csv(os.path.join(DATA_DIR, 'dpc-covid19-ita-lombardia-2020.csv'), parse_dates=['data'], low_memory=False)
    lomb = region_df[region_df['denominazione_regione'] == 'Lombardia'].sort_values('data')
    day_lomb = lomb[lomb['data'].dt.date <= pd.Timestamp('2020-07-31').date()]

    with open(os.path.join(HERE, "results", f"thres_{args.threshold:g}.pkl"), "rb") as handle:
        result = pickle.load(handle)

    model = result["model"]
    final_params = result["final_params"]
    print(result["changes"], day_lomb['data'].iloc[result["changes"] - 1].dt.date.tolist())
    print(final_params)

    # the code's p_0E, p_0I, p_0A are stick-breaking probabilities (SEIRAH.make_p_0); pi_0 is the
    # initial distribution itself
    pi_0 = dict(zip(["p_0S", "p_0E", "p_0I", "p_0R", "p_0A", "p_0H"], np.ravel(model.make_p_0().numpy())))

    # all estimated parameters; a changing one is an array, a constant one a float
    def value(param):
        v = np.atleast_1d(final_params[param])
        return v if param in model.change_par_keys else float(v[0])

    # the changing parameters first, so that they are in the same order in every segment
    labels = {"beta_A": "β<sub>A</sub>", "q_I": "q<sub>I</sub>", "q_R": "q<sub>R</sub>",
              "gamma_R": "γ<sub>R</sub>", "rho": "ρ", "delta": "δ", "gamma_H": "γ<sub>H</sub>",
              "p_0E": "π<sub>0,E</sub>", "p_0I": "π<sub>0,I</sub>", "p_0A": "π<sub>0,A</sub>"}
    estimated = model.change_par_keys + model.statio_par_keys
    assert set(estimated) <= set(labels)
    to_plot = {}
    for param, label in labels.items():
        if param not in estimated:
            continue
        to_plot[label] = pi_0[param] if param.startswith("p_0") else value(param)
    print(to_plot)

    fig = plot_epidemic_curve_with_changes(day_lomb.reset_index(), result["changes"], to_plot)
    name = "covid.png" if args.threshold == PAPER_THRESHOLD else f"covid_thres{args.threshold:g}.png"
    fig.write_image(os.path.join(HERE, name), width = 1213, height = 468, scale = 3)
