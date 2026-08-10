#!/usr/bin/env python3
"""
Generic CSV plotting script with TOML configuration and pluggable backends.

Usage:
    python graph.py data.csv --config config.toml
    python graph.py --create  # Creates template config.toml
    python graph.py --list-options  # Lists all available config options
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# TOML support for Python < 3.11
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

# Backend modules
import graph_matplotlib
import graph_plotly

# Load configuration options from separate file
try:
    from Internal.config_options import CONFIG_OPTIONS
except ImportError:
    print(
        "Error: Internal/config_options.py not found. Please ensure the "
        "Internal/ directory exists with config_options.py"
    )
    sys.exit(1)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generic CSV plotting script with TOML configuration and "
        "pluggable backends"
    )
    parser.add_argument(
        "csv_files",
        nargs="*",
        help="Path(s) to CSV file(s) (optional if --create or --list-options "
        "is used)",
    )
    parser.add_argument(
        "--config",
        "-c",
        default="config.toml",
        help="Path to config TOML file (default: config.toml)",
    )
    parser.add_argument(
        "--create",
        action="store_true",
        help="Create a template config.toml and exit",
    )
    parser.add_argument(
        "--list-options",
        action="store_true",
        help="List all available configuration options",
    )
    parser.add_argument(
        "--backend",
        choices=["matplotlib", "plotly"],
        help="Override the plotting backend (matplotlib or plotly)",
    )

    return parser.parse_args()


def list_config_options() -> None:
    """Print all available configuration options."""
    print("Available configuration options:")
    print("=" * 50)
    for option, description in sorted(CONFIG_OPTIONS.items()):
        print(f"{option:<25} - {description}")
    print("\nSearch for 'Option: <key>' in the code to find relevant sections.")


def load_template_config() -> str:
    """Load configuration template from Internal/templateConfig.toml."""
    template_path = Path(__file__).parent / "Internal" / "templateConfig.toml"

    if not template_path.exists():
        raise FileNotFoundError(
            f"Template file not found: {template_path}\n"
            "Please ensure Internal/templateConfig.toml exists in the script "
            "directory."
        )

    try:
        with open(template_path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as error:
        raise RuntimeError(f"Error loading template file: {error}") from error


def create_template_config() -> None:
    """Create a template configuration file."""
    config_path = Path("config.toml")
    if config_path.exists():
        print(
            f"Error: {config_path} already exists. Remove it first or choose a "
            "different name."
        )
        sys.exit(1)

    try:
        template_content = load_template_config()
        with open(config_path, "w", encoding="utf-8") as file:
            file.write(template_content)
        print(f"Created template configuration: {config_path.absolute()}")
        print(
            "Edit the file, uncomment needed options, then run: python "
            "graph.py your_data.csv"
        )
    except Exception as error:
        print(f"Error creating template: {error}")
        sys.exit(1)


def load_config(config_path: str) -> dict[str, Any]:
    """Load configuration from TOML file."""
    try:
        with open(config_path, "rb") as file:
            config = tomllib.load(file)
        return config
    except FileNotFoundError:
        print(f"Error: Configuration file not found: {config_path}")
        print("Run with --create to generate a template.")
        sys.exit(1)
    except Exception as error:
        print(f"Error parsing configuration file: {error}")
        sys.exit(1)


def read_data(csv_path: str, config: dict[str, Any]) -> pd.DataFrame:
    """Read and validate CSV data."""
    # Option: csv_separator
    separator = config.get("csv_separator", ",")

    # Option: case_sensitive_columns
    case_sensitive = config.get("case_sensitive_columns", True)

    # Option: decimal_separator
    decimal_separator = config.get("decimal_separator", ".")

    # Option: thousand_separator
    thousand_separator = config.get("thousand_separator", None)

    try:
        dataframe = pd.read_csv(
            csv_path,
            sep=separator,
            decimal=decimal_separator,
            thousands=thousand_separator,
        )
    except FileNotFoundError:
        print(f"Error: CSV file not found: {csv_path}")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print(f"Error: CSV file is empty: {csv_path}")
        sys.exit(1)
    except pd.errors.ParserError as error:
        print(f"Error parsing CSV: {error}")
        sys.exit(1)

    # Option: case_sensitive_columns
    if not case_sensitive:
        dataframe.columns = dataframe.columns.str.lower()

    return dataframe


def validate_columns(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str | list[str],
    config: dict[str, Any],
) -> tuple[str, list[str]]:
    """Validate that required columns exist in the dataframe."""
    # Option: case_sensitive_columns
    case_sensitive = config.get("case_sensitive_columns", True)
    available_columns = dataframe.columns.tolist()

    def find_column(column_name: str, column_type: str) -> str:
        search_name = column_name if case_sensitive else column_name.lower()
        matching_columns = [
            column
            for column in available_columns
            if (column if case_sensitive else column.lower()) == search_name
        ]

        if not matching_columns:
            print(f"Error: {column_type} column '{column_name}' not found in CSV.")
            print(f"Available columns: {', '.join(available_columns)}")
            sys.exit(1)

        return matching_columns[0]

    # Option: x_column
    actual_x_column = find_column(x_column, "x-axis")

    # Option: y_column
    y_column_names = [y_column] if isinstance(y_column, str) else y_column
    actual_y_columns = []
    for column_name in y_column_names:
        actual_name = find_column(column_name, "y-axis")
        actual_y_columns.append(actual_name)

    for column_name in actual_y_columns:
        dataframe[column_name] = pd.to_numeric(
            dataframe[column_name], errors="coerce"
        )

    for column_name in actual_y_columns:
        nan_count = dataframe[column_name].isna().sum()
        if nan_count > 0:
            print(
                f"Warning: {nan_count} non-numeric values found in column "
                f"'{column_name}' and converted to NaN"
            )

    return actual_x_column, actual_y_columns


def create_and_save_plot(
    dataframe: pd.DataFrame,
    csv_path: str,
    config: dict[str, Any],
    backend: str,
    all_dataframes: list[pd.DataFrame] | None = None,
    csv_names: list[str] | None = None,
) -> None:
    """Delegate to appropriate backend for plotting.

    If all_dataframes/csv_names are provided (multi-CSV mode), all datasets are
    plotted together on a single figure, each labeled by its CSV filename.
    """
    # Validate columns first (on the first dataframe)
    x_column = config["x_column"]
    y_column = config["y_column"]
    actual_x_column, actual_y_columns = validate_columns(
        dataframe, x_column, y_column, config
    )

    # Add validated columns to config for backend use
    config["_validated_columns"] = (actual_x_column, actual_y_columns)

    if backend == "matplotlib":
        if all_dataframes is not None:
            figure = graph_matplotlib.create_multi_plot(
                all_dataframes, csv_names, config
            )
            graph_matplotlib.save_or_show_plot(figure, csv_path, config)
        else:
            figure = graph_matplotlib.create_plot(dataframe, config)
            graph_matplotlib.save_or_show_plot(figure, csv_path, config)
    elif backend == "plotly":
        if all_dataframes is not None:
            figure = graph_plotly.create_multi_plot(all_dataframes, csv_names, config)
            graph_plotly.save_or_show_plot(figure, csv_path, config)
        else:
            figure = graph_plotly.create_plot(dataframe, config)
            graph_plotly.save_or_show_plot(figure, csv_path, config)
    else:
        print(
            f"Error: Unsupported backend '{backend}'. Use 'matplotlib' or 'plotly'."
        )
        sys.exit(1)


def assert_same_columns(
    dataframes: list[pd.DataFrame], csv_paths: list[str]
) -> None:
    """Assert that all dataframes share identical column names."""
    if len(dataframes) < 2:
        return
    reference_columns = list(dataframes[0].columns)
    for dataframe, path in zip(dataframes[1:], csv_paths[1:]):
        other_columns = list(dataframe.columns)
        if other_columns != reference_columns:
            print("Error: CSV files have mismatched columns.")
            print(f"  Reference file:  {csv_paths[0]} -> {reference_columns}")
            print(f"  Mismatched file: {path}      -> {other_columns}")
            print(
                "All CSV files must have identical column names to be plotted "
                "together."
            )
            sys.exit(1)


def main() -> None:
    """Main execution function."""
    arguments = parse_arguments()

    # Option: --list-options
    if arguments.list_options:
        list_config_options()
        sys.exit(0)

    # Option: --create
    if arguments.create:
        if arguments.csv_files:
            print("Error: --create cannot be used with a CSV file argument.")
            sys.exit(1)
        create_template_config()
        sys.exit(0)

    if not arguments.csv_files:
        print(
            "Error: CSV file path is required (unless using --list-options or "
            "--create)."
        )
        sys.exit(1)

    # Load configuration
    config = load_config(arguments.config)

    # Determine backend
    backend = arguments.backend or config.get("backend", "matplotlib")
    if backend not in ["matplotlib", "plotly"]:
        print(
            f"Error: Invalid backend '{backend}'. Must be 'matplotlib' or 'plotly'."
        )
        sys.exit(1)

    # Validate required config options
    required_options = ["x_column", "y_column"]
    for option in required_options:
        if option not in config:
            print(f"Error: Missing required configuration option: {option}")
            sys.exit(1)

    # Read CSV data
    csv_paths = arguments.csv_files
    if len(csv_paths) == 1:
        # Single CSV: original behaviour
        dataframe = read_data(csv_paths[0], config)
        create_and_save_plot(dataframe, csv_paths[0], config, backend)
    else:
        # Multi-CSV: read all, verify identical columns, plot together
        dataframes = [read_data(path, config) for path in csv_paths]
        assert_same_columns(dataframes, csv_paths)
        csv_names = [Path(path).stem for path in csv_paths]
        create_and_save_plot(
            dataframes[0],
            csv_paths[0],
            config,
            backend,
            all_dataframes=dataframes,
            csv_names=csv_names,
        )


if __name__ == "__main__":
    main()
