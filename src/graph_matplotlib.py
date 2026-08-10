"""Matplotlib backend for graph.py."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def parse_time_seconds(values, time_format: str = "auto") -> Optional[pd.Series]:
    """Parse hh:mm / mm:ss / h:mm:ss time strings to total seconds.

    Args:
        values: Values to parse.
        time_format: "auto" (default), "hh:mm", "mm:ss", or "h:mm:ss".
            In auto mode, a three-part value is h:mm:ss; a two-part value
            defaults to hh:mm since elapsed-time columns like "Time" are
            overwhelmingly hours:min.

    Returns:
        A pandas Series of total seconds, or None if nothing matches.
    """
    string_series = pd.Series(values).astype(str).str.strip()
    part_count = string_series.str.count(":") + 1

    time_format = (time_format or "auto").lower()
    if time_format == "auto":
        time_format = "h:mm:ss" if (part_count == 3).any() else "hh:mm"

    if time_format == "mm:ss":  # 0:05 -> 5s
        minutes_seconds = string_series.str.extract(
            r"^(?P<minutes>\d+):(?P<seconds>[0-5]?\d)$", expand=True
        )
        if minutes_seconds["minutes"].notna().any():
            return (
                minutes_seconds["minutes"].astype(float) * 60
                + minutes_seconds["seconds"].astype(float)
            )

    if time_format == "hh:mm":  # 2:01 -> 7260s
        hours_minutes = string_series.str.extract(
            r"^(?P<hours>\d+):(?P<minutes>\d{2})$", expand=True
        )
        if hours_minutes["hours"].notna().any():
            return (
                hours_minutes["hours"].astype(float) * 3600
                + hours_minutes["minutes"].astype(float) * 60
            )

    if time_format == "h:mm:ss":  # 1:02:03 -> 3723s
        hours_minutes_seconds = string_series.str.extract(
            r"^(?P<hours>\d+):(?P<minutes>[0-5]?\d):(?P<seconds>[0-5]?\d)$",
            expand=True,
        )
        if hours_minutes_seconds["hours"].notna().any():
            return (
                hours_minutes_seconds["hours"].astype(float) * 3600
                + hours_minutes_seconds["minutes"].astype(float) * 60
                + hours_minutes_seconds["seconds"].astype(float)
            )

    # Plain numeric
    return pd.to_numeric(string_series, errors="coerce")


def format_time_seconds(seconds: float) -> str:
    """Convert seconds to h:mm, e.g. 300 -> '0:05', 7260 -> '2:01'."""
    rounded_seconds = int(round(seconds))
    hours, remainder = divmod(rounded_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}"


def parse_interval_seconds(value) -> Optional[float]:
    """Accept an interval as plain seconds (300) or '5min'/'5m' -> seconds."""
    if value is None:
        return None

    string_value = str(value).strip().lower()
    if string_value.endswith("min"):
        try:
            return float(string_value[:-3]) * 60
        except ValueError:
            return None

    if string_value.endswith("m"):
        try:
            return float(string_value[:-1]) * 60
        except ValueError:
            return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def convert_x_to_numeric(x_values) -> Optional[pd.Series]:
    """Best-effort numeric conversion of x values, detecting known formats.

    Handles: plain numbers, 'mm:ss', and 'h:mm:ss' time strings (-> total
    seconds). Returns a numeric pandas Series, or None if no format matches.
    """
    string_series = pd.Series(x_values)
    cleaned_strings = string_series.astype(str).str.strip()

    # 1) Plain numeric values (int/float, incl. negatives & decimals)
    numeric_values = pd.to_numeric(cleaned_strings, errors="coerce")
    if numeric_values.notna().any():
        return numeric_values

    # 2) mm:ss  (e.g. "0:05" -> 5 seconds)
    minutes_seconds_match = cleaned_strings.str.extract(
        r"^(?P<minutes>\d+):(?P<seconds>[0-5]?\d)$", expand=True
    )
    if minutes_seconds_match["minutes"].notna().any():
        return (
            minutes_seconds_match["minutes"].astype(float) * 60
            + minutes_seconds_match["seconds"].astype(float)
        )

    # 3) h:mm:ss  (e.g. "1:02:03" -> 3723 seconds)
    hours_minutes_seconds_match = cleaned_strings.str.extract(
        r"^(?P<hours>\d+):(?P<minutes>[0-5]?\d):(?P<seconds>[0-5]?\d)$",
        expand=True,
    )
    if hours_minutes_seconds_match["hours"].notna().any():
        return (
            hours_minutes_seconds_match["hours"].astype(float) * 3600
            + hours_minutes_seconds_match["minutes"].astype(float) * 60
            + hours_minutes_seconds_match["seconds"].astype(float)
        )

    return None


def apply_tick_interval(
    axes: Axes,
    axis_name: str,
    configuration: Dict[str, Any],
    explicit_ticks_provided: bool = False,
) -> None:
    """Apply tick interval filtering to reduce tick density."""
    interval_key = f"{axis_name}_tick_interval"
    ticks_key = f"{axis_name}_ticks"
    labels_key = f"{axis_name}_tick_labels"

    if interval_key not in configuration:
        return

    interval = configuration[interval_key]
    if interval <= 1:
        return

    if axis_name == "x":
        get_tick_values = axes.get_xticks
        get_tick_labels = axes.get_xticklabels
        set_tick_values = axes.set_xticks
        set_tick_labels = axes.set_xticklabels
    else:
        get_tick_values = axes.get_yticks
        get_tick_labels = axes.get_yticklabels
        set_tick_values = axes.set_yticks
        set_tick_labels = axes.set_yticklabels

    if explicit_ticks_provided:
        if ticks_key in configuration:
            tick_values = configuration[ticks_key]
            tick_indices = list(range(0, len(tick_values), interval))
            if len(tick_values) - 1 not in tick_indices:
                tick_indices.append(len(tick_values) - 1)
            set_tick_values([tick_values[index] for index in tick_indices])

            if labels_key in configuration:
                tick_labels = configuration[labels_key]
                set_tick_labels([tick_labels[index] for index in tick_indices])
        return

    tick_values = get_tick_values()
    tick_labels = [label.get_text() for label in get_tick_labels()]

    if len(tick_values) > 1:
        new_tick_indices = list(range(0, len(tick_values), interval))
        if len(tick_values) - 1 not in new_tick_indices:
            new_tick_indices.append(len(tick_values) - 1)

        set_tick_values([tick_values[index] for index in new_tick_indices])
        if tick_labels:
            set_tick_labels([tick_labels[index] for index in new_tick_indices])


def apply_x_range_ticks(
    axes: Axes,
    dataframes: List[pd.DataFrame],
    configuration: Dict[str, Any],
    x_column: str,
    position_based: bool = False,
    global_x_values: Optional[List[Any]] = None,
) -> bool:
    """Place evenly spaced x-ticks across the full data range.

    Config option: x_range_tick_interval (interval step, must be > 0).
    Uses a numeric interpretation of x (plain numbers, or mm:ss / h:mm:ss
    time strings -> seconds) so an even spread can be computed even when the
    raw x values are strings.
    """
    interval = configuration.get("x_range_tick_interval")
    if interval is None:
        return False

    try:
        interval = float(interval)
    except (TypeError, ValueError):
        print("Warning: x_range_tick_interval must be a number; ignoring.")
        return False

    if interval <= 0:
        return False

    combined_x_values = pd.concat(
        [dataframe[x_column] for dataframe in dataframes], ignore_index=True
    )
    x_numeric_values = convert_x_to_numeric(combined_x_values)
    if x_numeric_values is None:
        print(
            "Warning: x_range_tick_interval could not interpret x data "
            "(not numeric, mm:ss, or h:mm:ss); skipping."
        )
        return False

    x_numeric_values = x_numeric_values.dropna()
    if x_numeric_values.empty:
        return False

    x_minimum = float(x_numeric_values.min())
    x_maximum = float(x_numeric_values.max())

    start = np.floor(x_minimum / interval) * interval
    end = np.ceil(x_maximum / interval) * interval
    tick_values = np.arange(start, end + interval * 1e-9, interval)

    if position_based and global_x_values is not None:
        global_numeric_values = convert_x_to_numeric(global_x_values)
        if global_numeric_values is None or global_numeric_values.dropna().empty:
            return False

        global_numeric_values = global_numeric_values.dropna()
        position_list = []
        label_list = []
        for tick_value in tick_values:
            nearest_index = (global_numeric_values - tick_value).abs().idxmin()
            position_list.append(nearest_index)
            label_list.append(global_x_values[nearest_index])

        axes.set_xticks(position_list)
        axes.set_xticklabels(label_list)
    else:
        axes.set_xticks(tick_values)
        axes.set_xticklabels([f"{tick_value:g}" for tick_value in tick_values])

    return True


def _configure_y_axis(axes: Axes, configuration: Dict[str, Any]) -> None:
    """Apply y-axis limits, scale, and tick label formatting."""
    y_axis_limit_minimum = configuration.get("y_limit_min", None)
    y_axis_limit_maximum = configuration.get("y_limit_max", None)
    if y_axis_limit_minimum is not None or y_axis_limit_maximum is not None:
        axes.set_ylim(y_axis_limit_minimum, y_axis_limit_maximum)

    y_axis_scale = configuration.get("y_scale", "linear")
    if y_axis_scale == "log":
        axes.set_yscale("log")
    elif y_axis_scale != "linear":
        print(f"Warning: Unknown y_scale '{y_axis_scale}', using linear")

    # Format y-axis to show plain numbers - only for linear scale.
    # This prevents AttributeError with LogFormatterSciNotation.
    if y_axis_scale == "linear":
        axes.ticklabel_format(style="plain", axis="y")


def _annotate_bars(axes: Axes, bars) -> None:
    """Add count labels on top of each bar."""
    for bar in bars:
        bar_height = bar.get_height()
        if not pd.isna(bar_height):
            axes.annotate(
                f"{bar_height:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar_height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )


def create_plot(dataframe: pd.DataFrame, configuration: Dict[str, Any]) -> Figure:
    """Create a single-dataset plot using matplotlib."""
    x_column = configuration["x_column"]
    y_column = configuration["y_column"]
    plot_type = configuration.get("plot_type", "line")
    title = configuration.get("title", "CSV Data Plot")
    legend = configuration.get("legend", True)
    bar_count_labels = configuration.get("bar_count_labels", False)
    sort_by_x = configuration.get("sort_by_x", False)
    x_axis_label = configuration.get("x_label", x_column)
    y_axis_label = configuration.get("y_label", None)
    figure_size = configuration.get("figsize", [12, 7])
    x_tick_rotation_degrees = configuration.get("x_tick_rotation", 0)

    actual_x_column, actual_y_columns = configuration["_validated_columns"]

    if sort_by_x:
        sorted_dataframe = (
            dataframe.sort_values(by=actual_x_column).reset_index(drop=True)
        )
    else:
        sorted_dataframe = dataframe.copy()

    x_data = sorted_dataframe[actual_x_column]
    y_data_series_list = [
        sorted_dataframe[column] for column in actual_y_columns
    ]

    if y_axis_label is None:
        y_axis_label = (
            actual_y_columns[0] if len(actual_y_columns) == 1 else "Values"
        )

    figure, axes = plt.subplots(figsize=figure_size)

    _configure_y_axis(axes, configuration)

    for series_index, (y_data, column_name) in enumerate(
        zip(y_data_series_list, actual_y_columns)
    ):
        if plot_type == "line":
            axes.plot(
                x_data, y_data, label=column_name, marker="o", linewidth=2
            )
        elif plot_type == "bar":
            bar_width = (
                0.8 / len(y_data_series_list)
                if len(y_data_series_list) > 1
                else 0.8
            )
            x_positions = x_data
            if len(y_data_series_list) > 1:
                x_positions = range(len(x_data))
                axes.bar(
                    [
                        position + series_index * bar_width
                        for position in x_positions
                    ],
                    y_data,
                    width=bar_width,
                    label=column_name,
                    alpha=0.8,
                )
            else:
                bars = axes.bar(
                    x_positions, y_data, label=column_name, alpha=0.8
                )
                if bar_count_labels:
                    _annotate_bars(axes, bars)
        elif plot_type == "scatter":
            axes.scatter(x_data, y_data, label=column_name, alpha=0.7, s=50)
        else:
            raise ValueError(
                f"Unsupported plot type '{plot_type}'. "
                "Use 'line', 'bar', or 'scatter'."
            )

    axes.set_title(title, fontsize=14, fontweight="bold")
    axes.set_xlabel(x_axis_label, fontsize=12)
    axes.set_ylabel(y_axis_label, fontsize=12)

    explicit_x_ticks_provided = "x_ticks" in configuration
    explicit_y_ticks_provided = "y_ticks" in configuration

    if explicit_x_ticks_provided:
        axes.set_xticks(configuration["x_ticks"])

    if "x_tick_labels" in configuration:
        axes.set_xticklabels(configuration["x_tick_labels"])

    if explicit_y_ticks_provided:
        axes.set_yticks(configuration["y_ticks"])

    apply_tick_interval(axes, "x", configuration, explicit_x_ticks_provided)
    apply_tick_interval(axes, "y", configuration, explicit_y_ticks_provided)

    if x_tick_rotation_degrees != 0:
        plt.setp(
            axes.get_xticklabels(),
            rotation=x_tick_rotation_degrees,
            ha="right",
        )

    if legend and (
        len(actual_y_columns) > 1 or plot_type in ["bar", "scatter"]
    ):
        axes.legend(loc="best")

    axes.grid(True, alpha=0.3)

    plt.tight_layout()
    return figure


def save_or_show_plot(
    figure: Figure, csv_file_path: str, configuration: Dict[str, Any]
) -> None:
    """Save plot to file or display it using matplotlib."""
    save_to_file = configuration.get("savefile", False)
    filename = configuration.get("filename", "auto")

    if save_to_file:
        if filename == "auto":
            filename = Path(csv_file_path).stem + ".png"

        try:
            figure.savefig(filename, dpi=300, bbox_inches="tight")
            print(f"Plot saved to: {filename}")
        except Exception as error:
            raise RuntimeError(f"Error saving plot: {error}") from error
            plt.show() # Attempt to salvage
    else:
        plt.show()



def create_multi_plot(
    dataframes: List[pd.DataFrame],
    csv_file_names: List[str],
    configuration: Dict[str, Any],
) -> Figure:
    """Create a multi-dataset plot using matplotlib."""
    plot_type = configuration.get("plot_type", "line")
    title = configuration.get("title", "CSV Data Plot")
    legend = configuration.get("legend", True)
    bar_count_labels = configuration.get("bar_count_labels", False)
    sort_by_x = configuration.get("sort_by_x", False)
    x_axis_label = configuration.get("x_label", configuration["x_column"])
    y_axis_label = configuration.get("y_label", None)
    figure_size = configuration.get("figsize", [12, 7])
    x_tick_rotation_degrees = configuration.get("x_tick_rotation", 0)
    actual_x_column, actual_y_columns = configuration["_validated_columns"]

    if y_axis_label is None:
        y_axis_label = (
            actual_y_columns[0] if len(actual_y_columns) == 1 else "Values"
        )

    dataset_count = len(dataframes)
    y_column_count = len(actual_y_columns)

    # ---- Range-tick time mode: evenly spaced ticks over a stretched, real
    #      proportional time axis. x_range_tick_interval sets the spacing.
    interval_seconds = parse_interval_seconds(
        configuration.get("x_range_tick_interval")
    )
    time_mode_enabled = False
    x_value_to_seconds_map = {}
    if interval_seconds and interval_seconds > 0 and sort_by_x:
        combined_x_values = pd.concat(
            [dataframe[actual_x_column] for dataframe in dataframes],
            ignore_index=True,
        )
        time_format = configuration.get("x_time_format", "auto")
        seconds_series = parse_time_seconds(combined_x_values, time_format)
        if seconds_series is not None and not seconds_series.dropna().empty:
            time_mode_enabled = True
            x_value_to_seconds_map = dict(
                zip(
                    combined_x_values.astype(str).tolist(),
                    seconds_series.astype(float).tolist(),
                )
            )

    # ---- Build plot dataframes with the x representation to use
    plot_dataframes = []
    global_x_values = None
    for dataframe in dataframes:
        dataframe_copy = dataframe.copy()
        if time_mode_enabled:
            dataframe_copy["_x_numeric"] = (
                dataframe_copy[actual_x_column]
                .astype(str)
                .map(x_value_to_seconds_map)
            )
            dataframe_copy = dataframe_copy.sort_values("_x_numeric")
        plot_dataframes.append(dataframe_copy)

    if sort_by_x and not time_mode_enabled:
        # Existing position-based chronological ordering.
        combined_x_values = pd.concat(
            [dataframe[actual_x_column] for dataframe in dataframes],
            ignore_index=True,
        )
        try:
            global_x_values = (
                combined_x_values.sort_values().drop_duplicates().tolist()
            )
        except TypeError:
            global_x_values = (
                combined_x_values.astype(str)
                .sort_values()
                .drop_duplicates()
                .tolist()
            )

        x_value_to_position_map = {
            value: position for position, value in enumerate(global_x_values)
        }
        for position, dataframe_copy in enumerate(plot_dataframes):
            dataframe_copy["_x_pos"] = dataframe_copy[actual_x_column].map(
                x_value_to_position_map
            )
            plot_dataframes[position] = dataframe_copy.sort_values("_x_pos")

    figure, axes = plt.subplots(figsize=figure_size)

    _configure_y_axis(axes, configuration)

    # Plot each dataset, labeling each trace with its CSV filename.
    for dataset_index, (dataframe, csv_file_name) in enumerate(
        zip(plot_dataframes, csv_file_names)
    ):
        if time_mode_enabled:
            x_data = dataframe["_x_numeric"]
        elif sort_by_x:
            x_data = dataframe["_x_pos"]
        else:
            x_data = dataframe[actual_x_column]

        for column_index, column_name in enumerate(actual_y_columns):
            y_data = dataframe[column_name]
            label = csv_file_name

            if plot_type == "line":
                axes.plot(
                    x_data, y_data, label=label, marker="o", linewidth=2
                )
            elif plot_type == "bar":
                bar_width = (
                    0.8 / (dataset_count * y_column_count)
                    if (dataset_count > 1 or y_column_count > 1)
                    else 0.8
                )
                bar_offset = (
                    dataset_index * y_column_count + column_index
                ) * bar_width
                if dataset_count > 1 or y_column_count > 1:
                    x_positions = range(len(x_data))
                    bars = axes.bar(
                        [
                            position + bar_offset
                            for position in x_positions
                        ],
                        y_data,
                        width=bar_width,
                        label=label,
                        alpha=0.8,
                    )
                else:
                    bars = axes.bar(
                        x_data, y_data, label=label, alpha=0.8
                    )
                if bar_count_labels:
                    _annotate_bars(axes, bars)
            elif plot_type == "scatter":
                axes.scatter(x_data, y_data, label=label, alpha=0.7, s=50)
            else:
                raise ValueError(
                    f"Unsupported plot type '{plot_type}'. "
                    "Use 'line', 'bar', or 'scatter'."
                )

    axes.set_title(title, fontsize=14, fontweight="bold")
    axes.set_xlabel(x_axis_label, fontsize=12)
    axes.set_ylabel(y_axis_label, fontsize=12)

    # ---- X ticks
    explicit_x_ticks_provided = "x_ticks" in configuration

    if explicit_x_ticks_provided:
        axes.set_xticks(configuration["x_ticks"])
    elif time_mode_enabled:
        # Real proportional time axis that stretches with the data.
        seconds_series = pd.concat(
            [dataframe["_x_numeric"] for dataframe in plot_dataframes],
            ignore_index=True,
        ).dropna()
        x_minimum_seconds = float(seconds_series.min())
        x_maximum_seconds = float(seconds_series.max())
        axes.set_xlim(x_minimum_seconds, x_maximum_seconds)

        # Exact ticks at the interval, spanning the whole range.
        start = np.floor(x_minimum_seconds / interval_seconds) * interval_seconds
        end = np.ceil(x_maximum_seconds / interval_seconds) * interval_seconds
        axes.set_xticks(
            np.arange(start, end + interval_seconds * 1e-9, interval_seconds)
        )
        axes.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: format_time_seconds(value))
        )
    else:
        position_based = sort_by_x and global_x_values is not None
        range_ticks_applied = apply_x_range_ticks(
            axes,
            dataframes,
            configuration,
            actual_x_column,
            position_based,
            global_x_values,
        )
        if not range_ticks_applied and position_based:
            axes.set_xticks(range(len(global_x_values)))
            axes.set_xticklabels(global_x_values)

    if "x_tick_labels" in configuration:
        axes.set_xticklabels(configuration["x_tick_labels"])

    # ---- Y ticks
    explicit_y_ticks_provided = "y_ticks" in configuration
    if explicit_y_ticks_provided:
        axes.set_yticks(configuration["y_ticks"])

    apply_tick_interval(axes, "x", configuration, explicit_x_ticks_provided)
    apply_tick_interval(axes, "y", configuration, explicit_y_ticks_provided)

    if x_tick_rotation_degrees != 0:
        plt.setp(
            axes.get_xticklabels(),
            rotation=x_tick_rotation_degrees,
            ha="right",
        )

    # Option: legend - always shown in multi mode to identify each file's line.
    if legend:
        axes.legend(loc="best")

    axes.grid(True, alpha=0.3)

    plt.tight_layout()
    return figure
