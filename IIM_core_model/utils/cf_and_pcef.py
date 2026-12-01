import logging

import numpy as np
import pandas as pd

from IIM_core_model.utils.params_loading import initialize_model_df

logger = logging.getLogger("IIM_model")

def generate_cf_pcef(seg_params: pd.DataFrame, inputs: dict, config: dict):
    """
    This function generates files corresponding to the pce factors and capacity factors for each of the segments for every time period.
    The generated files are:
    - capacity_factors.csv
    - pce_factors.csv

    Both are generated inside the subproducts folder
    """

    speeds = inputs['measured_speed']

    pre_processing_df = initialize_model_df(seg_params, inputs, [config['years'][0]], config, hourly=config['hourly'])

    df = compute_pce_factor(pre_processing_df, speeds, config)

    df = compute_cf(df, seg_params, speeds, config)

def get_speed(row, config: dict):

    gp_pce = (
        row["TotalLights"] * config['pce_multipliers']['LV'] + 
        row["TotalMediumA"] * config['pce_multipliers']['MVA'] +
        row["TotalMediumB"] * config['pce_multipliers']['MVB'] +
        row["TotalHeavyA"] * config['pce_multipliers']['HVA'] +
        row["TotalHeavyB"] * config['pce_multipliers']['HVB']
    )

    speedGP =  row["Speed GP"] / (1 + row["Alpha GP"] * ((gp_pce / row["Capacity GP"]) ** row["Beta GP"]))

    timeGP = 60 * row["Length"] / speedGP

    gp_vc = gp_pce / row["Capacity GP"]

    return pd.Series([speedGP, timeGP], index=["Speed GP","Time GP"])

def get_pce_factors(row, speeds, config):

    measured_speed = speeds.loc[row['Period']][row['SegDir']]

    gp_pce = (
        row["TotalLights"] * config['pce_multipliers']['LV'] + 
        row["TotalMediumA"] * config['pce_multipliers']['MVA'] +
        row["TotalMediumB"] * config['pce_multipliers']['MVB'] +
        row["TotalHeavyA"] * config['pce_multipliers']['HVA'] +
        row["TotalHeavyB"] * config['pce_multipliers']['HVB']
    )

    if measured_speed < row['Speed GP'] - 10:

        gp_pce_aux = row["Capacity GP"] * ((row['Speed GP'] / (measured_speed * row['Alpha GP']) - 1 / row['Alpha GP']) ** (1 / row['Beta GP']))

        pce_factor = gp_pce_aux / gp_pce

        pce_factor = np.clip(pce_factor,a_min =0.7, a_max = 1)

        if measured_speed < row['Speed GP'] - 1:

            if (row["Period"] == "AM-Peak") or (row["Period"] == "PM-Peak"):

                pce_factor = gp_pce_aux / gp_pce
                pce_factor = np.clip(pce_factor, a_min = 1, a_max = 1.35)

            else:

                pce_factor = gp_pce_aux / gp_pce
                pce_factor = np.clip(pce_factor, a_min = 0.7, a_max = 1.2)
    
    else:
        pce_factor = 1
    
    return pce_factor

def get_capacity(row, speeds, config):

    measured_speed = speeds.loc[row['Period']][row['SegDir']]

    gp_pce = (
        row["TotalLights"] * config['pce_multipliers']['LV'] + 
        row["TotalMediumA"] * config['pce_multipliers']['MVA'] +
        row["TotalMediumB"] * config['pce_multipliers']['MVB'] +
        row["TotalHeavyA"] * config['pce_multipliers']['HVA'] +
        row["TotalHeavyB"] * config['pce_multipliers']['HVB']
    )

    if (measured_speed < row['Speed GP'] - 10):

        capacity = gp_pce / ((row['Speed GP'] / (measured_speed * row['Alpha GP']) - 1 / row['Alpha GP']) ** (1 / row['Beta GP']))

        capacity_factor = capacity / row["Capacity GP"]

    else:
        capacity_factor = 1

    return capacity_factor

def compute_pce_factor(pre_processing_df: pd.DataFrame, speeds: pd.DataFrame, config) -> pd.DataFrame:
    
    df = pre_processing_df

    df[["Speed GP Real", "Time GP"]] = df.apply(
        lambda row: get_speed(row, config),
        axis=1, result_type='expand'
    )

    df["PCE Factor"] = df.apply(
        lambda row: get_pce_factors(row, speeds, config),
        axis=1
    )

    pce_factor = df.pivot(
        index=["Period"],
        columns="SegDir",
        values="PCE Factor"
    )

    df["TotalLights"] = df.apply(
        lambda row: row["TotalLights"] * pce_factor.loc[row["Period"], row["SegDir"]],
        axis=1
    )

    df["TotalMediumA"] = df.apply(
        lambda row: row["TotalMediumA"] * pce_factor.loc[row["Period"], row["SegDir"]],
        axis=1
    )

    df["TotalMediumB"] = df.apply(
        lambda row: row["TotalMediumB"] * pce_factor.loc[row["Period"], row["SegDir"]],
        axis=1
    )

    df["TotalHeavyA"] = df.apply(
        lambda row: row["TotalHeavyA"] * pce_factor.loc[row["Period"], row["SegDir"]],
        axis=1
    )

    df["TotalHeavyB"] = df.apply(
        lambda row: row["TotalHeavyB"] * pce_factor.loc[row["Period"], row["SegDir"]],
        axis=1
    )

    pce_factor.to_csv(config['pce_factor_file'])

    return df


def compute_cf(pre_processing_df: pd.DataFrame,  seg_params: pd.DataFrame, speeds: pd.DataFrame, config):
    
    df = pre_processing_df

    df["Capacity Factor"] = df.apply(
        lambda row: get_pce_factors(row, speeds, config),
        axis=1
    )

    cap_factor = df.pivot(
        index=["Period"],
        columns="SegDir",
        values="Capacity Factor"
    )

    cap_factor.to_csv(config['cf_file'])