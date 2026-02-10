#!/usr/bin/env python3
"""Command-line interface for the equity screener."""

import argparse
import sys
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run quantitative equity screen using WRDS data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--date",
        type=str,
        default=datetime.now().strftime("%Y-%m-%d"),
        help="Screen as-of date (YYYY-MM-DD)",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=50,
        help="Number of top stocks to return",
    )

    parser.add_argument(
        "--min-mktcap",
        type=float,
        default=10_000_000,
        help="Minimum market cap in thousands (default: 10B = 10,000,000)",
    )

    parser.add_argument(
        "--value-weight",
        type=float,
        default=1 / 3,
        help="Weight for value factors in composite (0-1)",
    )

    parser.add_argument(
        "--quality-weight",
        type=float,
        default=1 / 3,
        help="Weight for quality factors in composite (0-1)",
    )

    parser.add_argument(
        "--mispricing-weight",
        type=float,
        default=1 / 3,
        help="Weight for mispricing signals in composite (0-1)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename (default: screen_YYYYMMDD.csv)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Output directory",
    )

    parser.add_argument(
        "--excel",
        action="store_true",
        help="Export to Excel format instead of CSV",
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force refresh all data (bypass cache)",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Lazy imports to allow --help without dependencies
    # Add src to path for development
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

    from equity_screener.screening.screener import EquityScreener, ScreenerConfig
    from equity_screener.output.formatter import OutputFormatter

    # Validate weights sum to ~1
    total_weight = args.value_weight + args.quality_weight + args.mispricing_weight
    if abs(total_weight - 1.0) > 0.01:
        print(f"Warning: Factor weights sum to {total_weight:.2f}, expected 1.0")

    # Create configuration
    config = ScreenerConfig(
        min_mktcap=args.min_mktcap,
        value_weight=args.value_weight,
        quality_weight=args.quality_weight,
        mispricing_weight=args.mispricing_weight,
    )

    # Initialize screener
    try:
        screener = EquityScreener(config=config)
    except ValueError as e:
        print(f"Error initializing screener: {e}")
        print("Make sure your .env file contains WRDS_USER and WRDS_PASSWORD")
        return 1

    # Run screen
    try:
        results = screener.run(
            as_of_date=args.date,
            top_n=args.top,
            force_refresh=args.no_cache,
        )
    except Exception as e:
        print(f"Error running screen: {e}")
        return 1

    # Format and export results
    formatter = OutputFormatter(output_dir=args.output_dir)

    # Generate default filename if not provided
    if args.output:
        filename = args.output
    else:
        date_str = args.date.replace("-", "")
        ext = ".xlsx" if args.excel else ".csv"
        filename = f"screen_{date_str}{ext}"

    # Export
    if args.excel:
        output_path = formatter.to_excel(results, filename)
    else:
        output_path = formatter.to_csv(results, filename, formatted=True)

    print(f"\nResults exported to: {output_path}")

    # Print summary
    if not args.quiet:
        formatter.print_summary(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
