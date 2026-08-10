"""
Matplotlib backend for graph.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any

def parse_time_seconds(values, fmt="auto"):
    """Parse hh:mm / mm:ss / h:mm:ss time strings to total seconds.

    fmt: "auto" (default), "hh:mm", "mm:ss", or "h:mm:ss".
    In auto mode, a three-part value is h:mm:ss; a two-part value defaults to
    hh:mm since elapsed-time columns like "Time" are overwhelmingly hours:min.
    Return None if nothing matches.
    """
    s = pd.Series(values).astype(str).str.strip()
    n = s.str.count(':') + 1

    fmt = (fmt or "auto").lower()
    if fmt == "auto":
        fmt = "h:mm:ss" if (n == 3).any() else "hh:mm"

    if fmt == "mm:ss":                       # 0:05 -> 5s
        m = s.str.extract(r'^(?P<m>\d+):(?P<s>[0-5]?\d)$', expand=True)
        if m['m'].notna().any():
            return m['m'].astype(float) * 60 + m['s'].astype(float)
    elif fmt == "hh:mm":                     # 2:01 -> 7260s
        h = s.str.extract(r'^(?P<h>\d+):(?P<m>\d{2})$', expand=True)
        if h['h'].notna().any():
            return h['h'].astype(float) * 3600 + h['m'].astype(float) * 60
    elif fmt == "h:mm:ss":                   # 1:02:03 -> 3723s
        h = s.str.extract(r'^(?P<h>\d+):(?P<m>[0-5]?\d):(?P<s>[0-5]?\d)$',
                          expand=True)
        if h['h'].notna().any():
            return (h['h'].astype(float) * 3600 + h['m'].astype(float) * 60
                    + h['s'].astype(float))
    else:                                    # plain numeric
        return pd.to_numeric(s, errors='coerce')
    return None

def format_time_seconds(sec):
    """Seconds -> h:mm, e.g. 300 -> '0:05', 7260 -> '2:01'."""
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}:{m:02d}"

def parse_interval_seconds(val):
    """Accept an interval as plain seconds (300) or '5min'/'5m' -> seconds."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if s.endswith('min'):
        try:
            return float(s[:-3]) * 60
        except ValueError:
            return None
    if s.endswith('m'):
        try:
            return float(s[:-1]) * 60
        except ValueError:
            return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None

def convert_x_to_numeric(x_series):
    """Best-effort numeric conversion of x values, detecting known formats.

    Handles: plain numbers, 'mm:ss', and 'h:mm:ss' time strings (-> total
    seconds). Returns a numeric pd.Series, or None if no format matches.
    """
    s = pd.Series(x_series)
    cleaned = s.astype(str).str.strip()

    # 1) Plain numeric values (int/float, incl. negatives & decimals)
    num = pd.to_numeric(cleaned, errors='coerce')
    if num.notna().any():
        return num

    # 2) mm:ss  (e.g. "0:05" -> 5 seconds)
    mmss = cleaned.str.extract(r'^(?P<m>\d+):(?P<s>[0-5]?\d)$', expand=True)
    if mmss['m'].notna().any():
        return mmss['m'].astype(float) * 60 + mmss['s'].astype(float)

    # 3) h:mm:ss  (e.g. "1:02:03" -> 3723 seconds)
    hms = cleaned.str.extract(
        r'^(?P<h>\d+):(?P<m>[0-5]?\d):(?P<s>[0-5]?\d)$', expand=True)
    if hms['h'].notna().any():
        return (hms['h'].astype(float) * 3600
                + hms['m'].astype(float) * 60
                + hms['s'].astype(float))

    return None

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


def apply_x_range_ticks(ax, dataframes, config, x_col,
                        is_position_based=False, global_x=None):
    """Place evenly spaced x-ticks across the full data range.

    Config option: x_range_tick_interval (interval step, must be > 0).
    Uses a numeric interpretation of x (plain numbers, or mm:ss / h:mm:ss
    time strings -> seconds) so an even spread can be computed even when the
    raw x values are strings.
    """
    interval = config.get("x_range_tick_interval")
    if interval is None:
        return False
    try:
        interval = float(interval)
    except (TypeError, ValueError):
        print("Warning: x_range_tick_interval must be a number; ignoring.")
        return False
    if interval <= 0:
        return False

    import numpy as np

    combined = pd.concat([df[x_col] for df in dataframes], ignore_index=True)
    x_nums = convert_x_to_numeric(combined)
    if x_nums is None:
        print("Warning: x_range_tick_interval could not interpret x data "
              "(not numeric, mm:ss, or h:mm:ss); skipping.")
        return False
    x_nums = x_nums.dropna()
    if x_nums.empty:
        return False

    xmin, xmax = float(x_nums.min()), float(x_nums.max())

    start = np.floor(xmin / interval) * interval
    end = np.ceil(xmax / interval) * interval
    tick_vals = np.arange(start, end + interval * 1e-9, interval)

    if is_position_based and global_x is not None:
        # Category axis: snap each interval tick to the nearest actual x
        # value, and label it with the original (pre-conversion) string.
        g_nums = convert_x_to_numeric(global_x)
        if g_nums is None or g_nums.dropna().empty:
            return False
        g_nums = g_nums.dropna()
        pos_list, lab_list = [], []
        for v in tick_vals:
            idx = (g_nums - v).abs().idxmin()
            pos_list.append(idx)          # axis position 0..N-1
            lab_list.append(global_x[idx])
        ax.set_xticks(pos_list)
        ax.set_xticklabels(lab_list)
    else:
        ax.set_xticks(tick_vals)
        ax.set_xticklabels([f"{v:g}" for v in tick_vals])

    return True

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

def create_multi_plot(dataframes, csv_names, config):
    plot_type = config.get("plot_type", "line")
    title = config.get("title", "CSV Data Plot")
    legend = config.get("legend", True)
    bar_labels = config.get("bar_count_labels", False)
    sort_by_x = config.get("sort_by_x", False)
    x_label = config.get("x_label", config["x_column"])
    y_label = config.get("y_label", None)
    figsize = config.get("figsize", [12, 7])
    x_tick_rotation = config.get("x_tick_rotation", 0)
    actual_x, actual_y_columns = config['_validated_columns']

    if y_label is None:
        y_label = actual_y_columns[0] if len(actual_y_columns) == 1 else "Values"

    n_datasets = len(dataframes)
    n_y_cols = len(actual_y_columns)


    # ---- Range-tick time mode: evenly spaced ticks over a stretched, real
    #      proportional time axis. x_range_tick_interval sets the spacing.
    interval_s = parse_interval_seconds(config.get("x_range_tick_interval"))
    time_mode = False
    x_time_map = {}
    if interval_s and interval_s > 0 and sort_by_x:
        combined_x = pd.concat([df[actual_x] for df in dataframes],
                               ignore_index=True)
        fmt = config.get("x_time_format", "auto")
        seconds = parse_time_seconds(combined_x, fmt)
        if seconds is not None and not seconds.dropna().empty:
            time_mode = True
            x_time_map = dict(zip(combined_x.astype(str).tolist(),
                                  seconds.astype(float).tolist()))

    # ---- Build plot dataframes with the x representation to use
    plot_dfs = []
    global_x = None
    for df in dataframes:
        d = df.copy()
        if time_mode:
            d['_x_numeric'] = d[actual_x].astype(str).map(x_time_map)
            d = d.sort_values('_x_numeric')
        else:
            d = d.copy()
        plot_dfs.append(d)

    if sort_by_x and not time_mode:
        # existing position-based chronological ordering
        combined_x = pd.concat([df[actual_x] for df in dataframes],
                               ignore_index=True)
        try:
            global_x = combined_x.sort_values().drop_duplicates().tolist()
        except TypeError:
            global_x = combined_x.astype(str).sort_values().drop_duplicates().tolist()
        x_positions = {v: i for i, v in enumerate(global_x)}
        for d in plot_dfs:
            d['_x_pos'] = d[actual_x].map(x_positions)
            d = d.sort_values('_x_pos')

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
        if time_mode:
            x_data = df['_x_numeric']
        elif sort_by_x:
            x_data = df['_x_pos']
        else:
            x_data = df[actual_x]

        for i, col in enumerate(actual_y_columns):
            y_data = df[col]
            label = csv_name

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

    # ---- X ticks
    explicit_x_ticks = "x_ticks" in config
    if time_mode:
        # Real proportional time axis that stretches with the data.
        secs = pd.concat([df['_x_numeric'] for df in plot_dfs],
                         ignore_index=True).dropna()
        xmin_s, xmax_s = float(secs.min()), float(secs.max())
        ax.set_xlim(xmin_s, xmax_s)
        # Exact ticks at the interval, spanning the whole range
        import numpy as np
        start = np.floor(xmin_s / interval_s) * interval_s
        end = np.ceil(xmax_s / interval_s) * interval_s
        ax.set_xticks(np.arange(start, end + interval_s * 1e-9, interval_s))
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: format_time_seconds(v)))
    elif sort_by_x and global_x is not None and not explicit_x_ticks:
        ax.set_xticks(range(len(global_x)))
        ax.set_xticklabels(global_x)
    if explicit_x_ticks:
        ax.set_xticks(config["x_ticks"])


    # Option: x_tick_labels
    # ----- Force a chronological category axis when sort_by_x is on -----
    explicit_x_ticks = "x_ticks" in config
    is_position_based = sort_by_x and global_x is not None

    # Option: x_range_tick_interval - evenly spaced ticks over full range
    range_ticks_applied = apply_x_range_ticks(
        ax, dataframes, config, actual_x, is_position_based, global_x
    )

    if not range_ticks_applied and is_position_based and not explicit_x_ticks:
        ax.set_xticks(range(len(global_x)))
        ax.set_xticklabels(global_x)
    if explicit_x_ticks:
        ax.set_xticks(config["x_ticks"])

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
