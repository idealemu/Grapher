"""
Plotly backend for graph.py
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, Any


def apply_tick_interval(config: Dict[str, Any], axis: str) -> list:
    """Helper to get tick interval settings for plotly."""
    # Option: x_tick_interval or y_tick_interval
    interval_key = f"{axis}_tick_interval"

    # Option: x_ticks or y_ticks
    ticks_key = f"{axis}_ticks"

    # Option: x_tick_labels or y_tick_labels
    labels_key = f"{axis}_tick_labels"

    if interval_key not in config:
        return config.get(ticks_key, None)

    interval = config[interval_key]
    if interval <= 1:
        return config.get(ticks_key, None)

    # For explicit ticks, apply interval but ensure last tick is shown
    if ticks_key in config:
        ticks = config[ticks_key]
        # Apply interval but ensure last tick is shown
        tick_indices = list(range(0, len(ticks), interval))
        # Option: x/y_ticks always show last tick
        if len(ticks) - 1 not in tick_indices:
            tick_indices.append(len(ticks) - 1)
        return [ticks[i] for i in tick_indices]

    return None


def create_plot(df: pd.DataFrame, config: Dict[str, Any]) -> go.Figure:
    """Create the plot using plotly."""
    # Option: x_column
    x_col = config["x_column"]

    # Option: y_column
    y_col = config["y_column"]

    # Option: plot_type
    plot_type = config.get("plot_type", "line")

    # Option: title
    title = config.get("title", "CSV Data Plot")

    # Option: legend
    legend = config.get("legend", True)

    # Option: bar_count_labels
    bar_labels = config.get("bar_count_labels", False)

    # Option: sort_by_x
    sort_by_x = config.get("sort_by_x", False)

    # Option: x_label
    x_label = config.get("x_label", x_col)

    # Option: y_label
    y_label = config.get("y_label", None)

    # Option: figsize
    figsize = config.get("figsize", [12, 7])

    # Get validated columns from config
    actual_x, actual_y_columns = config['_validated_columns']

    if sort_by_x:
        df_sorted = df.sort_values(by=actual_x).reset_index(drop=True)
    else:
        df_sorted = df.copy()

    x_data = df_sorted[actual_x]
    y_data_list = [df_sorted[col] for col in actual_y_columns]

    if y_label is None:
        y_label = actual_y_columns[0] if len(actual_y_columns) == 1 else "Values"

    # Create figure
    fig = go.Figure()

    # Add traces
    for i, (y_data, col_name) in enumerate(zip(y_data_list, actual_y_columns)):

        # Option: plot_type
        if plot_type == "line":
            fig.add_trace(go.Scatter(
                x=x_data,
                y=y_data,
                mode='lines+markers',
                name=col_name,
                line=dict(width=2),
                marker=dict(size=6)
            ))
        elif plot_type == "bar":
            fig.add_trace(go.Bar(
                x=x_data,
                y=y_data,
                name=col_name,
                opacity=0.8,
                text=y_data if bar_labels else None,
                textposition='outside' if bar_labels else None
            ))
        elif plot_type == "scatter":
            fig.add_trace(go.Scatter(
                x=x_data,
                y=y_data,
                mode='markers',
                name=col_name,
                marker=dict(size=8, opacity=0.7)
            ))
        else:
            raise ValueError(f"Unsupported plot type '{plot_type}'. Use 'line', 'bar', or 'scatter'.")

    # Prepare layout updates
    layout_updates = {
        'title': title,
        'xaxis_title': x_label,
        'yaxis_title': y_label,
        'showlegend': legend and (len(actual_y_columns) > 1 or plot_type in ["bar", "scatter"]),
        'width': int(figsize[0] * 100),
        'height': int(figsize[1] * 100),
        'template': "plotly_white"
    }

    # Option: y_limit_min, y_limit_max, y_scale
    y_limit_min = config.get("y_limit_min", None)
    y_limit_max = config.get("y_limit_max", None)
    y_scale = config.get("y_scale", "linear")

    yaxis_dict = {}
    if y_limit_min is not None or y_limit_max is not None:
        yaxis_dict['range'] = [y_limit_min, y_limit_max]
    if y_scale == "log":
        yaxis_dict['type'] = "log"
    elif y_scale == "linear":
        yaxis_dict['type'] = "linear"
    else:
        print(f"Warning: Unknown y_scale '{y_scale}', using linear")
        yaxis_dict['type'] = "linear"

    if yaxis_dict:
        layout_updates['yaxis'] = yaxis_dict

    fig.update_layout(**layout_updates)

    # Apply tick intervals
    x_ticks = apply_tick_interval(config, 'x')
    if x_ticks is not None:
        fig.update_xaxes(tickvals=x_ticks)

    y_ticks = apply_tick_interval(config, 'y')
    if y_ticks is not None:
        fig.update_yaxes(tickvals=y_ticks)

    # Option: x_tick_labels
    if "x_tick_labels" in config:
        fig.update_xaxes(tickvals=config["x_ticks"], ticktext=config["x_tick_labels"])

    # Option: y_ticks
    if "y_ticks" in config:
        fig.update_yaxes(tickvals=config["y_ticks"])

    # Option: x_tick_rotation
    if "x_tick_rotation" in config and config["x_tick_rotation"] != 0:
        fig.update_xaxes(tickangle=config["x_tick_rotation"])

    return fig


def save_or_show_plot(fig: go.Figure, csv_path: str, config: Dict[str, Any]) -> None:
    """Save plot to file or display it using plotly."""
    # Option: savefile
    savefile = config.get("savefile", False)

    # Option: filename
    filename = config.get("filename", "auto")

    if savefile:
        if filename == "auto":
            filename = Path(csv_path).stem + ".html"

        try:
            fig.write_html(filename)
            print(f"Plot saved to: {filename}")
        except Exception as e:
            raise RuntimeError(f"Error saving plot: {e}")
    else:
        fig.show()

def create_multi_plot(dataframes: list[pd.DataFrame], csv_names: list[str],
                      config: Dict[str, Any]) -> go.Figure:
    """Plot multiple datasets on the same plotly figure, one trace per CSV file."""
    # Option: plot_type
    plot_type = config.get("plot_type", "line")

    # Option: title
    title = config.get("title", "CSV Data Plot")

    # Option: legend
    legend = config.get("legend", True)

    # Option: bar_count_labels
    bar_labels = config.get("bar_count_labels", False)

    # Option: sort_by_x
    sort_by_x = config.get("sort_by_x", False)

    # Option: x_label
    x_label = config.get("x_label", config["x_column"])

    # Option: y_label
    y_label = config.get("y_label", None)

    # Option: figsize
    figsize = config.get("figsize", [12, 7])

    # Get validated columns from config
    actual_x, actual_y_columns = config['_validated_columns']

    if y_label is None:
        y_label = actual_y_columns[0] if len(actual_y_columns) == 1 else "Values"

    n_datasets = len(dataframes)
    n_y_cols = len(actual_y_columns)

    # ----- sort_by_x: single global chronological x ordering across ALL datasets
    global_x = None
    plot_dfs: list[pd.DataFrame] = []
    if sort_by_x:
        combined_x = pd.concat([df[actual_x] for df in dataframes], ignore_index=True)
        try:
            global_x = combined_x.sort_values().drop_duplicates().tolist()
        except TypeError:
            global_x = combined_x.astype(str).sort_values().drop_duplicates().tolist()
        x_positions = {v: i for i, v in enumerate(global_x)}
        for df in dataframes:
            d = df.copy()
            d['_x_pos'] = d[actual_x].map(x_positions)
            d = d.sort_values('_x_pos')
            plot_dfs.append(d)
    else:
        plot_dfs = [df.copy() for df in dataframes]

    fig = go.Figure()

    # Add traces, labeling each with its CSV filename stem
    for ds_idx, (df, csv_name) in enumerate(zip(plot_dfs, csv_names)):
        x_data = df['_x_pos'] if sort_by_x else df[actual_x]

        for i, col in enumerate(actual_y_columns):
            y_data = df[col]
            name = csv_name  # trace name maps it to its CSV file

            # Option: plot_type
            if plot_type == "line":
                fig.add_trace(go.Scatter(
                    x=x_data, y=y_data,
                    mode='lines+markers',
                    name=name,
                    line=dict(width=2),
                    marker=dict(size=6)
                ))
            elif plot_type == "bar":
                width = 0.8 / (n_datasets * n_y_cols) if (n_datasets > 1 or n_y_cols > 1) else 0.8
                bar_offset = (ds_idx * n_y_cols + i) * width
                if n_datasets > 1 or n_y_cols > 1:
                    x_pos = [p + bar_offset for p in range(len(x_data))]
                else:
                    x_pos = list(x_data)
                fig.add_trace(go.Bar(
                    x=x_pos, y=y_data,
                    name=name, opacity=0.8, width=width,
                    text=y_data if bar_labels else None,
                    textposition='outside' if bar_labels else None
                ))
            elif plot_type == "scatter":
                fig.add_trace(go.Scatter(
                    x=x_data, y=y_data,
                    mode='markers',
                    name=name,
                    marker=dict(size=8, opacity=0.7)
                ))
            else:
                raise ValueError(f"Unsupported plot type '{plot_type}'. Use 'line', 'bar', or 'scatter'.")

    # Prepare layout updates
    layout_updates = {
        'title': title,
        'xaxis_title': x_label,
        'yaxis_title': y_label,
        'showlegend': legend,
        'width': int(figsize[0] * 100),
        'height': int(figsize[1] * 100),
        'template': "plotly_white"
    }

    # Option: y_limit_min, y_limit_max, y_scale
    y_limit_min = config.get("y_limit_min", None)
    y_limit_max = config.get("y_limit_max", None)
    y_scale = config.get("y_scale", "linear")

    yaxis_dict = {}
    if y_limit_min is not None or y_limit_max is not None:
        yaxis_dict['range'] = [y_limit_min, y_limit_max]
    if y_scale == "log":
        yaxis_dict['type'] = "log"
    elif y_scale == "linear":
        yaxis_dict['type'] = "linear"
    else:
        print(f"Warning: Unknown y_scale '{y_scale}', using linear")
        yaxis_dict['type'] = "linear"

    if yaxis_dict:
        layout_updates['yaxis'] = yaxis_dict

    # ----- Force a chronological x-axis when sort_by_x is on -----
    # Ticks sit at the integer indices (0..n) and are relabelled with real values.
    if sort_by_x and global_x is not None and "x_ticks" not in config:
        fig.update_xaxes(
            tickvals=list(range(len(global_x))),
            ticktext=[str(v) for v in global_x]
        )
    elif "x_ticks" in config:
        fig.update_xaxes(tickvals=config["x_ticks"])

    fig.update_layout(**layout_updates)

    # Apply tick intervals
    x_ticks = apply_tick_interval(config, 'x')
    if x_ticks is not None:
        fig.update_xaxes(tickvals=x_ticks)

    y_ticks = apply_tick_interval(config, 'y')
    if y_ticks is not None:
        fig.update_yaxes(tickvals=y_ticks)

    # Option: x_tick_labels
    if "x_tick_labels" in config:
        fig.update_xaxes(tickvals=config["x_ticks"], ticktext=config["x_tick_labels"])

    # Option: y_ticks
    if "y_ticks" in config:
        fig.update_yaxes(tickvals=config["y_ticks"])

    # Option: x_tick_rotation
    if "x_tick_rotation" in config and config["x_tick_rotation"] != 0:
        fig.update_xaxes(tickangle=config["x_tick_rotation"])

    return fig
