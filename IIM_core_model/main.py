import argparse
import logging
import os
import yaml

from IIM_core_model.utils.example import help
from IIM_core_model.utils.logger import get_logger
from IIM_core_model.utils.params_loading import initialize_seg_params, initialize_inputs, process_counts, initialize_model_df, pre_processing_vals
from IIM_core_model.utils.cf_and_pcef import generate_cf_pcef
from IIM_core_model.utils.processing_functions import optimize_toll
from IIM_core_model.utils.generate_pivot import create_run_folder, generate_pivot
from IIM_core_model.utils.generate_revenue_stream import generate_revenue_stream

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def merge_dicts(base, new):
    """Recursively merge two dictionaries"""
    for key, value in new.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            merge_dicts(base[key], value)
        else:
            base[key] = value
    return base


def main():
    parser = argparse.ArgumentParser(description="My App")

    # Allow multiple --config arguments
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Path to config file (can be used multiple times)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging level (default: INFO)",
    )

    args = parser.parse_args()

    logging.basicConfig(level=args.log_level)
    logger = get_logger()
    logger.info("Starting IIM_model")

    final_config = {}

    for config_path in args.config:
        cfg = load_yaml(config_path)
        final_config = merge_dicts(final_config, cfg)

    seg_params = initialize_seg_params(final_config['segment_file'])
    seg_params = seg_params.set_index(seg_params.columns[0])
    seg_params.index.name = "SegDir"
    seg_params['Cap_GP'] = seg_params['Lanes_GP'] * seg_params['CapPerLane_GP']

    inputs = initialize_inputs(final_config['input_file'], final_config)

    """inputs contains:
        - ``suppression``    : suppression factors by period and year
        - ``measured_speed`` : measured speeds by hour and segment-direction
        - ``growth_LV``      : light-vehicle growth rates by segment and year
        - ``growth_HV``      : heavy-vehicle growth rates by segment and year
        - ``counts``         : hourly counts by segment, direction and class
    """

    generate_cf_pcef(seg_params, inputs, final_config)

    # df_counts = process_counts(inputs['counts'], final_config['hour_to_period'], final_config['hourly'])

    pre_processing_df = initialize_model_df(seg_params, inputs, final_config['years'], final_config, hourly=final_config['hourly'])

    pre_processing_df = pre_processing_vals(pre_processing_df, seg_params, inputs, final_config['years'], final_config)

    toll_df = optimize_toll(pre_processing_df, final_config, seg_params)

    run_folder = create_run_folder(final_config)

    generate_pivot(toll_df, os.path.join(run_folder, 'pivot.xlsx'), final_config['years'])

    generate_revenue_stream(
        toll_df, os.path.join(run_folder, 'revenue_stream.xlsx'), final_config['years'], seg_params, final_config
    )

if __name__ == "__main__":
    main()