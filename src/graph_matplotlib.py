"""
Matplotlib backend for graph.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any


def apply_tick_interval(ax, axis: str, config: Dict[str, Any], is_explicit: bool = False):
    """Apply tick interval filtering to reduce tick density."""
    # Option: x_tick_interval or y_tick_interval
    interval_key = f"{axis}_tick_interval"

    # Option: x_ticks or y_ticks
    ticks_key = f"{axis}_ticks"

    # Option: x_tick_labels or y_tick_labels
    labels_key = f"{axis}_tick_labels"

    if interval_key not in config:
        return

    interval = config[interval_key]
    if interval <= 1:
        return

    if axis == 'x':
        get_ticks = ax.get_xticks
        get_labels = ax.get_xticklabels
        set_ticks = ax.set_xticks
        set_labels = ax.set_xticklabels
    else:
        get_ticks = ax.get_yticks
        get_labels = ax.get_yticklabels
        set_ticks = ax.set_yticks
        set_labels = ax.set_yticklabels

    if is_explicit:
        if ticks_key in config:
            ticks = config[ticks_key]
            # Apply interval but ensure last tick is shown
            tick_indices = list(range(0, len(ticks), interval))
            # Option: x/y_ticks always show last tick
            if len(ticks) - 1 not in tick_indices:
                tick_indices.append(len(ticks) - 1)
            set_ticks([ticks[i] for i in tick_indices])

            # Option: x_tick_labels or y_tick_labels
            if labels_key in config:
                labels = config[labels_key]
                set_labels([labels[i] for i in tick_indices])
        return

    ticks = get_ticks()
    labels = [label.get_text() for label in get_labels()]

    if len(ticks) > 1:
        new_tick_indices = list(range(0, len(ticks), interval))
        # Option: x/y_ticks always show last tick
        if len(ticks) - 1 not in new_tick_indices:
            new_tick_indices.append(len(ticks) - 1)

        set_ticks([ticks[i] for i in new_tick_indices])
        if labels:
            set_labels([labels[i] for i in new_tick_indices])


def create_plot(df: pd.DataFrame, config: Dict[str, Any]) -> plt.Figure:
    """Create the plot using matplotlib."""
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

    # Option: x_tick_rotation
    x_tick_rotation = config.get("x_tick_rotation", 0)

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

    fig, ax = plt.subplots(figsize=figsize)

    # Option: y_limit_min, y_limit_max
    y_limit_min = config.get("y_limit_min", None)
    y_limit_max = config.get("y_limit_max", None)
    if y_limit_min is not None or y_limit_max is not None:
        ax.set_ylim(y_limit_min, y_limit_max)

    # Option: y_scale
    y_scale = config.get("y_scale", "linear")
    if y_scale == "log":
        ax.set_yscale("log")
    elif y_scale != "linear":
        print(f"Warning: Unknown y_scale '{y_scale}', using linear")

    # Format y-axis to show proper numbers - only for linear scale
    # This prevents AttributeError with LogFormatterSciNotation
    if y_scale == "linear":
        ax.ticklabel_format(style='plain', axis='y')

    for i, (y_data, col_name) in enumerate(zip(y_data_list, actual_y_columns)):

        # Option: plot_type
        if plot_type == "line":
            ax.plot(x_data, y_data, label=col_name, marker='o', linewidth=2)
        elif plot_type == "bar":
            width = 0.8 / len(y_data_list) if len(y_data_list) > 1 else 0.8
            x_pos = x_data
            if len(y_data_list) > 1:
                x_pos = range(len(x_data))
                ax.bar([p + i*width for p in x_pos], y_data, 
                       width=width, label=col_name, alpha=0.8)
            else:
                bars = ax.bar(x_pos, y_data, label=col_name, alpha=0.8)
                # Option: bar_count_labels
                if bar_labels:
                    for bar in bars:
                        height = bar.get_height()
                        if not pd.isna(height):
                            ax.annotate(f'{height:.0f}',
                                        xy=(bar.get_x() + bar.get_width() / 2, height),
                                        xytext=(0, 3),
                                        textcoords="offset points",
                                        ha='center', va='bottom')
        elif plot_type == "scatter":
            ax.scatter(x_data, y_data, label=col_name, alpha=0.7, s=50)
        else:
            raise ValueError(f"Unsupported plot type '{plot_type}'. Use 'line', 'bar', or 'scatter'.")

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)

    explicit_x_ticks = "x_ticks" in config
    explicit_y_ticks = "y_ticks" in config

    if explicit_x_ticks:
        ax.set_xticks(config["x_ticks"])

    # Option: x_tick_labels
    if "x_tick_labels" in config:
        ax.set_xticklabels(config["x_tick_labels"])

    # Option: y_ticks
    if explicit_y_ticks:
        ax.set_yticks(config["y_ticks"])

    apply_tick_interval(ax, 'x', config, explicit_x_ticks)
    apply_tick_interval(ax, 'y', config, explicit_y_ticks)

    # Option: x_tick_rotation
    if x_tick_rotation != 0:
        plt.setp(ax.get_xticklabels(), rotation=x_tick_rotation, ha='right')

    # Option: legend
    if legend and (len(actual_y_columns) > 1 or plot_type in ["bar", "scatter"]):
        ax.legend(loc='best')

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def save_or_show_plot(fig: plt.Figure, csv_path: str, config: Dict[str, Any]) -> None:
    """Save plot to file or display it using matplotlib."""
    # Option: savefile
    savefile = config.get("savefile", False)

    # Option: filename
    filename = config.get("filename", "auto")

    if savefile:
        if filename == "auto":
            filename = Path(csv_path).stem + ".png"

        try:
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {filename}")
        except Exception as e:
            raise RuntimeError(f"Error saving plot: {e}")
    else:
        plt.show()

def create_multi_plot(dataframes: list[pd.DataFrame], csv_names: list[str],
                      config: Dict[str, Any]) -> plt.Figure:
    """Plot multiple datasets on the same figure, one line per CSV file."""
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

    # Option: x_tick_rotation
    x_tick_rotation = config.get("x_tick_rotation", 0)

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
            # Mixed / non-sortable types: fall back to string sort
            global_x = combined_x.astype(str).sort_values().drop_duplicates().tolist()
        x_positions = {v: i for i, v in enumerate(global_x)}
        for df in dataframes:
            d = df.copy()
            d['_x_pos'] = d[actual_x].map(x_positions)
            d = d.sort_values('_x_pos')  # keep each line in chronological order
            plot_dfs.append(d)
    else:
        plot_dfs = [df.copy() for df in dataframes]

    fig, ax = plt.subplots(figsize=figsize)

    # Option: y_limit_min, y_limit_max
    y_limit_min = config.get("y_limit_min", None)
    y_limit_max = config.get("y_limit_max", None)
    if y_limit_min is not None or y_limit_max is not None:
        ax.set_ylim(y_limit_min, y_limit_max)

    # Option: y_scale
    y_scale = config.get("y_scale", "linear")
    if y_scale == "log":
        ax.set_yscale("log")
    elif y_scale != "linear":
        print(f"Warning: Unknown y_scale '{y_scale}', using linear")

    if y_scale == "linear":
        ax.ticklabel_format(style='plain', axis='y')

    # Plot each dataset, labeling each trace with its CSV filename stem
    for ds_idx, (df, csv_name) in enumerate(zip(plot_dfs, csv_names)):
        # When sorting, plot against the shared chronological indices
        x_data = df['_x_pos'] if sort_by_x else df[actual_x]

        for i, col in enumerate(actual_y_columns):
            y_data = df[col]
            label = csv_name  # legend maps each line to its CSV file

            # Option: plot_type
            if plot_type == "line":
                ax.plot(x_data, y_data, label=label, marker='o', linewidth=2)
            elif plot_type == "bar":
                width = 0.8 / (n_datasets * n_y_cols) if (n_datasets > 1 or n_y_cols > 1) else 0.8
                bar_offset = (ds_idx * n_y_cols + i) * width
                if n_datasets > 1 or n_y_cols > 1:
                    x_pos = range(len(x_data))
                    bars = ax.bar([p + bar_offset for p in x_pos], y_data,
                                  width=width, label=label, alpha=0.8)
                else:
                    bars = ax.bar(x_data, y_data, label=label, alpha=0.8)
                # Option: bar_count_labels
                if bar_labels:
                    for bar in bars:
                        height = bar.get_height()
                        if not pd.isna(height):
                            ax.annotate(f'{height:.0f}',
                                        xy=(bar.get_x() + bar.get_width() / 2, height),
                                        xytext=(0, 3),
                                        textcoords="offset points",
                                        ha='center', va='bottom')
            elif plot_type == "scatter":
                ax.scatter(x_data, y_data, label=label, alpha=0.7, s=50)
            else:
                raise ValueError(f"Unsupported plot type '{plot_type}'. Use 'line', 'bar', or 'scatter'.")

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)

    # ----- Force a chronological category axis when sort_by_x is on -----
    # Position ticks at each global x value and label them with the real values.
    explicit_x_ticks = "x_ticks" in config
    if sort_by_x and global_x is not None and not explicit_x_ticks:
        ax.set_xticks(range(len(global_x)))
        ax.set_xticklabels(global_x)
    if explicit_x_ticks:
        ax.set_xticks(config["x_ticks"])

    # Option: x_tick_labels
    if "x_tick_labels" in config:
        ax.set_xticklabels(config["x_tick_labels"])

    # Option: y_ticks
    explicit_y_ticks = "y_ticks" in config
    if explicit_y_ticks:
        ax.set_yticks(config["y_ticks"])

    apply_tick_interval(ax, 'x', config, explicit_x_ticks)
    apply_tick_interval(ax, 'y', config, explicit_y_ticks)

    # Option: x_tick_rotation
    if x_tick_rotation != 0:
        plt.setp(ax.get_xticklabels(), rotation=x_tick_rotation, ha='right')

    # Option: legend - always shown in multi mode to identify each file's line
    if legend:
        ax.legend(loc='best')

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
