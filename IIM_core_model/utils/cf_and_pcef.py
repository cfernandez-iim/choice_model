import logging

import numpy as np
import pandas as pd

from IIM_core_model.utils.params_loading import initialize_model_df

logger = logging.getLogger("IIM_model")

def generate_cf_pcef(seg_params: pd.DataFrame, inputs: dict, output_folder: str, config: dict):
    """
    This function generates files corresponding to the pce factors and capacity factors for each of the segments for every time period.
    The generated files are:
    - capacity_factors.csv
    - pce_factors.csv

    Both are generated inside the subproducts folder
    """

    speeds = inputs['measured_speed']

    pre_processing_df = initialize_model_df(seg_params, inputs, config, [config['Years'][0]])

    pce_factors = compute_pce_factor(pre_processing_df, speeds, output_folder)

    cf = compute_cf(pre_processing_df, pce_factors, speeds, output_folder)

def compute_pce_factor(pre_processing_df: pd.DataFrame, speeds: pd.DataFrame, output_folder: str) -> pd.DataFrame:
    pass

def compute_cf(pre_processing_df: pd.DataFrame, pce_factors: pd.DataFrame, speeds: pd.DataFrame, output_folder: str):
    pass