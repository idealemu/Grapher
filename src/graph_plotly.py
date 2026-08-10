"""Plotly backend for graph.py."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from typing import Any, Dict, List, Optional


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
    configuration: Dict[str, Any], axis_name: str
) -> Optional[List[Any]]:
    """Filter explicit ticks by interval, keeping the last tick.

    Args:
        configuration: Plot configuration dictionary.
        axis_name: "x" or "y".

    Returns:
        A reduced list of tick values, or None if no explicit ticks or no
        interval is configured.
    """
    interval_key = f"{axis_name}_tick_interval"
    ticks_key = f"{axis_name}_ticks"

    if interval_key not in configuration:
        return configuration.get(ticks_key)

    interval = configuration[interval_key]
    if interval <= 1:
        return configuration.get(ticks_key)

    if ticks_key not in configuration:
        return None

    ticks = configuration[ticks_key]
    tick_indices = list(range(0, len(ticks), interval))
    if len(ticks) - 1 not in tick_indices:
        tick_indices.append(len(ticks) - 1)
    return [ticks[index] for index in tick_indices]


def compute_range_ticks(
    dataframes: List[pd.DataFrame],
    x_column: str,
    interval: Any,
    position_based: bool = False,
    global_x_values: Optional[List[Any]] = None,
) -> Optional[Dict[str, List[Any]]]:
    """Compute evenly spaced x-ticks across the full data range.

    Uses a numeric interpretation of x (plain numbers, or mm:ss / h:mm:ss
    time strings -> seconds) so an even spread can be computed even when the
    raw x values are strings.

    Args:
        dataframes: DataFrames containing the x column.
        x_column: Name of the x column.
        interval: Tick spacing. Must be a positive number.
        position_based: If True, snap each tick to the nearest global x
            position and label it with the original value.
        global_x_values: Full ordered list of x values for position-based axes.

    Returns:
        A dict with "tickvals" and "ticktext", or None if the x data cannot
        be interpreted numerically.
    """
    try:
        interval = float(interval)
    except (TypeError, ValueError):
        print("Warning: x_range_tick_interval must be a number; ignoring.")
        return None

    if interval <= 0:
        return None

    combined_x_values = pd.concat(
        [dataframe[x_column] for dataframe in dataframes], ignore_index=True
    )
    x_numeric_values = convert_x_to_numeric(combined_x_values)
    if x_numeric_values is None:
        print(
            "Warning: x_range_tick_interval could not interpret x data "
            "(not numeric, mm:ss, or h:mm:ss); skipping."
        )
        return None

    x_numeric_values = x_numeric_values.dropna()
    if x_numeric_values.empty:
        return None

    x_minimum = float(x_numeric_values.min())
    x_maximum = float(x_numeric_values.max())

    start = np.floor(x_minimum / interval) * interval
    end = np.ceil(x_maximum / interval) * interval
    tick_values = np.arange(start, end + interval * 1e-9, interval)

    if position_based and global_x_values is not None:
        global_numeric_values = convert_x_to_numeric(global_x_values)
        if global_numeric_values is None or global_numeric_values.dropna().empty:
            return None

        global_numeric_values = global_numeric_values.dropna()
        tick_positions = []
        tick_labels = []
        for tick_value in tick_values:
            nearest_index = (global_numeric_values - tick_value).abs().idxmin()
            tick_positions.append(nearest_index)
            tick_labels.append(str(global_x_values[nearest_index]))
        return {"tickvals": tick_positions, "ticktext": tick_labels}

    return {
        "tickvals": [float(value) for value in tick_values],
        "ticktext": [f"{value:g}" for value in tick_values],
    }


def _build_y_axis_layout(configuration: Dict[str, Any]) -> Dict[str, Any]:
    """Build the y-axis layout dictionary for plotly."""
    y_axis_layout = {}

    y_limit_minimum = configuration.get("y_limit_min", None)
    y_limit_maximum = configuration.get("y_limit_max", None)
    if y_limit_minimum is not None or y_limit_maximum is not None:
        y_axis_layout["range"] = [y_limit_minimum, y_limit_maximum]

    y_axis_scale = configuration.get("y_scale", "linear")
    if y_axis_scale == "log":
        y_axis_layout["type"] = "log"
    elif y_axis_scale == "linear":
        y_axis_layout["type"] = "linear"
    else:
        print(f"Warning: Unknown y_scale '{y_axis_scale}', using linear")
        y_axis_layout["type"] = "linear"

    return y_axis_layout


def _add_trace(
    figure: go.Figure,
    x_data: pd.Series,
    y_data: pd.Series,
    trace_name: str,
    plot_type: str,
    show_bar_labels: bool,
) -> None:
    """Add a single trace to a plotly figure."""
    if plot_type == "line":
        figure.add_trace(
            go.Scatter(
                x=x_data,
                y=y_data,
                mode="lines+markers",
                name=trace_name,
                line=dict(width=2),
                marker=dict(size=6),
            )
        )
    elif plot_type == "bar":
        figure.add_trace(
            go.Bar(
                x=x_data,
                y=y_data,
                name=trace_name,
                opacity=0.8,
                text=y_data if show_bar_labels else None,
                textposition="outside" if show_bar_labels else None,
            )
        )
    elif plot_type == "scatter":
        figure.add_trace(
            go.Scatter(
                x=x_data,
                y=y_data,
                mode="markers",
                name=trace_name,
                marker=dict(size=8, opacity=0.7),
            )
        )
    else:
        raise ValueError(
            f"Unsupported plot type '{plot_type}'. "
            "Use 'line', 'bar', or 'scatter'."
        )


def _apply_x_axis_configuration(
    figure: go.Figure,
    configuration: Dict[str, Any],
    dataframes: List[pd.DataFrame],
    actual_x_column: str,
    time_mode_enabled: bool,
    interval_seconds: Optional[float],
    global_x_values: Optional[List[Any]],
) -> None:
    """Apply tick values, labels, range, and rotation to the plotly x-axis."""
    x_axis_configuration = {}

    if time_mode_enabled and interval_seconds is not None:
        seconds_series = pd.concat(
            [dataframe["_x_numeric"] for dataframe in dataframes],
            ignore_index=True,
        ).dropna()
        x_minimum_seconds = float(seconds_series.min())
        x_maximum_seconds = float(seconds_series.max())

        x_axis_configuration["range"] = [
            x_minimum_seconds,
            x_maximum_seconds,
        ]

        start = np.floor(x_minimum_seconds / interval_seconds) * interval_seconds
        end = np.ceil(x_maximum_seconds / interval_seconds) * interval_seconds
        tick_seconds = np.arange(
            start, end + interval_seconds * 1e-9, interval_seconds
        )

        x_axis_configuration["tickvals"] = [
            float(value) for value in tick_seconds
        ]
        x_axis_configuration["ticktext"] = [
            format_time_seconds(value) for value in tick_seconds
        ]

    elif global_x_values is not None:
        x_axis_configuration["tickvals"] = list(range(len(global_x_values)))
        x_axis_configuration["ticktext"] = [
            str(value) for value in global_x_values
        ]

        range_tick_configuration = compute_range_ticks(
            dataframes,
            actual_x_column,
            configuration.get("x_range_tick_interval", 0),
            position_based=True,
            global_x_values=global_x_values,
        )
        if range_tick_configuration is not None:
            x_axis_configuration.update(range_tick_configuration)

    else:
        range_tick_configuration = compute_range_ticks(
            dataframes,
            actual_x_column,
            configuration.get("x_range_tick_interval", 0),
        )
        if range_tick_configuration is not None:
            x_axis_configuration.update(range_tick_configuration)

    explicit_x_ticks = apply_tick_interval(configuration, "x")
    if explicit_x_ticks is not None:
        x_axis_configuration["tickvals"] = explicit_x_ticks

    if "x_tick_labels" in configuration:
        x_axis_configuration["ticktext"] = configuration["x_tick_labels"]
        if "tickvals" not in x_axis_configuration and "x_ticks" in configuration:
            x_axis_configuration["tickvals"] = configuration["x_ticks"]

    if x_axis_configuration:
        figure.update_xaxes(**x_axis_configuration)

    x_tick_rotation_degrees = configuration.get("x_tick_rotation", 0)
    if x_tick_rotation_degrees != 0:
        figure.update_xaxes(tickangle=x_tick_rotation_degrees)


def create_plot(dataframe: pd.DataFrame, configuration: Dict[str, Any]) -> go.Figure:
    """Create a single-dataset plot using plotly."""
    x_column = configuration["x_column"]
    plot_type = configuration.get("plot_type", "line")
    title = configuration.get("title", "CSV Data Plot")
    legend = configuration.get("legend", True)
    show_bar_labels = configuration.get("bar_count_labels", False)
    sort_by_x = configuration.get("sort_by_x", False)
    x_axis_label = configuration.get("x_label", x_column)
    y_axis_label = configuration.get("y_label", None)
    figure_size = configuration.get("figsize", [12, 7])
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

    figure = go.Figure()

    for y_data, column_name in zip(y_data_series_list, actual_y_columns):
        _add_trace(
            figure, x_data, y_data, column_name, plot_type, show_bar_labels
        )

    layout_updates = {
        "title": title,
        "xaxis_title": x_axis_label,
        "yaxis_title": y_axis_label,
        "showlegend": legend and (
            len(actual_y_columns) > 1 or plot_type in ["bar", "scatter"]
        ),
        "width": int(figure_size[0] * 100),
        "height": int(figure_size[1] * 100),
        "template": "plotly_white",
    }

    y_axis_layout = _build_y_axis_layout(configuration)
    if y_axis_layout:
        layout_updates["yaxis"] = y_axis_layout

    figure.update_layout(**layout_updates)

    _apply_x_axis_configuration(
        figure,
        configuration,
        [sorted_dataframe],
        actual_x_column,
        time_mode_enabled=False,
        interval_seconds=None,
        global_x_values=None,
    )

    explicit_y_ticks = apply_tick_interval(configuration, "y")
    if explicit_y_ticks is not None:
        figure.update_yaxes(tickvals=explicit_y_ticks)

    if "y_ticks" in configuration:
        figure.update_yaxes(tickvals=configuration["y_ticks"])

    if "y_tick_labels" in configuration:
        tick_values = configuration.get("y_ticks", [])
        figure.update_yaxes(tickvals=tick_values, ticktext=configuration["y_tick_labels"])

    return figure


def create_multi_plot(
    dataframes: List[pd.DataFrame],
    csv_file_names: List[str],
    configuration: Dict[str, Any],
) -> go.Figure:
    """Create a multi-dataset plot using plotly."""
    plot_type = configuration.get("plot_type", "line")
    title = configuration.get("title", "CSV Data Plot")
    legend = configuration.get("legend", True)
    show_bar_labels = configuration.get("bar_count_labels", False)
    sort_by_x = configuration.get("sort_by_x", False)
    x_axis_label = configuration.get("x_label", configuration["x_column"])
    y_axis_label = configuration.get("y_label", None)
    figure_size = configuration.get("figsize", [12, 7])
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
        for index, dataframe_copy in enumerate(plot_dataframes):
            dataframe_copy["_x_pos"] = dataframe_copy[actual_x_column].map(
                x_value_to_position_map
            )
            plot_dataframes[index] = dataframe_copy.sort_values("_x_pos")

    figure = go.Figure()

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
            trace_name = csv_file_name

            if plot_type == "bar" and (
                dataset_count > 1 or y_column_count > 1
            ):
                bar_width = 0.8 / (dataset_count * y_column_count)
                bar_offset = (
                    dataset_index * y_column_count + column_index
                ) * bar_width
                x_positions = [
                    position + bar_offset
                    for position in range(len(x_data))
                ]
                figure.add_trace(
                    go.Bar(
                        x=x_positions,
                        y=y_data,
                        name=trace_name,
                        opacity=0.8,
                        width=bar_width,
                        text=y_data if show_bar_labels else None,
                        textposition="outside" if show_bar_labels else None,
                    )
                )
            else:
                _add_trace(
                    figure,
                    x_data,
                    y_data,
                    trace_name,
                    plot_type,
                    show_bar_labels,
                )

    layout_updates = {
        "title": title,
        "xaxis_title": x_axis_label,
        "yaxis_title": y_axis_label,
        "showlegend": legend,
        "width": int(figure_size[0] * 100),
        "height": int(figure_size[1] * 100),
        "template": "plotly_white",
    }

    y_axis_layout = _build_y_axis_layout(configuration)
    if y_axis_layout:
        layout_updates["yaxis"] = y_axis_layout

    figure.update_layout(**layout_updates)

    _apply_x_axis_configuration(
        figure,
        configuration,
        plot_dataframes,
        actual_x_column,
        time_mode_enabled,
        interval_seconds,
        global_x_values,
    )

    explicit_y_ticks = apply_tick_interval(configuration, "y")
    if explicit_y_ticks is not None:
        figure.update_yaxes(tickvals=explicit_y_ticks)

    if "y_ticks" in configuration:
        figure.update_yaxes(tickvals=configuration["y_ticks"])

    if "y_tick_labels" in configuration:
        tick_values = configuration.get("y_ticks", [])
        figure.update_yaxes(
            tickvals=tick_values, ticktext=configuration["y_tick_labels"]
        )

    return figure


def save_or_show_plot(
    figure: go.Figure, csv_file_path: str, configuration: Dict[str, Any]
) -> None:
    """Save plot to file or display it using plotly."""
    save_to_file = configuration.get("savefile", False)
    filename = configuration.get("filename", "auto")

    if filename.split(".")[-1] != "html":
        filename += ".html"

    if save_to_file:
        if filename == "auto":
            filename = Path(csv_file_path).stem + ".html"

        try:
            figure.write_html(filename)
            print(f"Plot saved to: {filename}")
        except Exception as error:
            raise RuntimeError(f"Error saving plot: {error}") from error
    else:
        figure.show()
