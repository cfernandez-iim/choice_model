import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("IIM_model")


def generate_revenue_stream(final_df: pd.DataFrame, file_name: str, years: list, seg_params: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Summarize the solved model into one annualized row per model year (revenue,
    transactions, AADT, toll/AADT-mile, capture, corridor PCE), interpolate the years
    in between, add a year-over-year %-change column next to every metric, and write
    the result to `file_name`.

    Requires the solved model dataframe to already carry the per-row revenue and
    transaction columns computed downstream of optimize_toll (RevenuePerDay*,
    DevRevenuePerDay*, TDOTRevenuePerDay*, BaseRevenuePerDay, TransactionsDay*,
    GPVehDay, "Highway Volume", "TotalVeh_hours") -- not just the capture-rate/toll
    columns optimize_toll itself produces.
    """
    output_df = pd.DataFrame(columns=[
        'Year', 'Total Revenue', 'Base Revenues', 'Dev Revenues', 'Dev Revenues 2x', 'Dev Revenues 3x',
        'Dev Revenues 4x', 'TDOT Revenues', 'TDOT Revenues 2x', 'TDOT Revenues 3x', 'TDOT Revenues 4x',
        'Total Transactions', 'Transactions Lights', 'Transactions Medium A', 'Transactions Medium B',
        'Transactions Heavy A', 'AADT', 'Toll/AADT/mi', 'Toll Lights', 'Toll Medium A', 'Toll Meadium B',
        'Toll Heavy A', 'Capture', 'Corridor PCE',
    ])  # AADT refers to ML

    annualization_factor = config['annualization_factor']
    traffic_annualization = config['traffic_annualization_factor']
    year_days = 365

    length_correction_factor = 1

    medium_a_toll_mult = config['toll_mult_medium_a']
    medium_b_toll_mult = config['toll_mult_medium_b']
    heavy_a_toll_mult = config['toll_mult_heavy_a_peak']

    sp = seg_params.copy()
    sp.index.name = "SegDir"

    for year in years:

        yearly_df = final_df[final_df["Year"] == year]

        # We compute the revenues

        revenues_df = yearly_df.groupby(['Segment', 'Direction'])[["RevenuePerDay"]].sum().reset_index()

        revenues_df_lights = yearly_df.groupby(['Segment', 'Direction'])[["RevenuePerDayLights"]].sum().reset_index()

        revenues_dev = yearly_df.groupby(['Segment', 'Direction'])[["DevRevenuePerDay"]].sum().reset_index()

        revenues_dev2x = yearly_df.groupby(['Segment', 'Direction'])[["DevRevenuePerDay2x"]].sum().reset_index()
        revenues_dev3x = yearly_df.groupby(['Segment', 'Direction'])[["DevRevenuePerDay3x"]].sum().reset_index()
        revenues_dev4x = yearly_df.groupby(['Segment', 'Direction'])[["DevRevenuePerDay4x"]].sum().reset_index()

        revenues_tdot = yearly_df.groupby(['Segment', 'Direction'])[["TDOTRevenuePerDay"]].sum().reset_index()

        revenues_tdot2x = yearly_df.groupby(['Segment', 'Direction'])[["TDOTRevenuePerDay2x"]].sum().reset_index()
        revenues_tdot3x = yearly_df.groupby(['Segment', 'Direction'])[["TDOTRevenuePerDay3x"]].sum().reset_index()
        revenues_tdot4x = yearly_df.groupby(['Segment', 'Direction'])[["TDOTRevenuePerDay4x"]].sum().reset_index()

        revenues_base = yearly_df.groupby(['Segment', 'Direction'])[["BaseRevenuePerDay"]].sum().reset_index()

        revenues_df["Annual Revenue"] = revenues_df["RevenuePerDay"] * annualization_factor

        revenues_df_lights["Annual Revenue"] = revenues_df_lights["RevenuePerDayLights"] * annualization_factor

        revenues_dev["Annual Revenue"] = revenues_dev["DevRevenuePerDay"] * annualization_factor

        revenues_dev2x["Annual Revenue"] = revenues_dev2x["DevRevenuePerDay2x"] * annualization_factor
        revenues_dev3x["Annual Revenue"] = revenues_dev3x["DevRevenuePerDay3x"] * annualization_factor
        revenues_dev4x["Annual Revenue"] = revenues_dev4x["DevRevenuePerDay4x"] * annualization_factor

        revenues_tdot["Annual Revenue"] = revenues_tdot["TDOTRevenuePerDay"] * annualization_factor

        revenues_tdot2x["Annual Revenue"] = revenues_tdot2x["TDOTRevenuePerDay2x"] * annualization_factor
        revenues_tdot3x["Annual Revenue"] = revenues_tdot3x["TDOTRevenuePerDay3x"] * annualization_factor
        revenues_tdot4x["Annual Revenue"] = revenues_tdot4x["TDOTRevenuePerDay4x"] * annualization_factor

        revenues_base["Annual Revenue"] = revenues_base["BaseRevenuePerDay"] * annualization_factor

        total_revenues = revenues_df["Annual Revenue"].sum() * length_correction_factor

        total_revenues_lights = revenues_df_lights["Annual Revenue"].sum() * length_correction_factor

        total_revenues_dev = revenues_dev["Annual Revenue"].sum() * length_correction_factor

        total_revenues_dev2x = revenues_dev2x["Annual Revenue"].sum() * length_correction_factor
        total_revenues_dev3x = revenues_dev3x["Annual Revenue"].sum() * length_correction_factor
        total_revenues_dev4x = revenues_dev4x["Annual Revenue"].sum() * length_correction_factor

        total_revenues_tdot = revenues_tdot["Annual Revenue"].sum() * length_correction_factor

        total_revenues_tdot2x = revenues_tdot2x["Annual Revenue"].sum() * length_correction_factor
        total_revenues_tdot3x = revenues_tdot3x["Annual Revenue"].sum() * length_correction_factor
        total_revenues_tdot4x = revenues_tdot4x["Annual Revenue"].sum() * length_correction_factor

        total_revenues_base = revenues_base["Annual Revenue"].sum() * length_correction_factor

        # We compute the total transactions

        transactions_df = yearly_df.groupby(['Segment', 'Direction'])[["TransactionsDay"]].sum().reset_index()

        transactions_df_lights = yearly_df.groupby(['Segment', 'Direction'])[["TransactionsDay_Lights"]].sum().reset_index()
        transactions_df_medium_A = yearly_df.groupby(['Segment', 'Direction'])[["TransactionsDay_MediumA"]].sum().reset_index()
        transactions_df_medium_B = yearly_df.groupby(['Segment', 'Direction'])[["TransactionsDay_MediumB"]].sum().reset_index()
        transactions_df_heavy_A = yearly_df.groupby(['Segment', 'Direction'])[["TransactionsDay_HeavyA"]].sum().reset_index()

        total_transactions = transactions_df["TransactionsDay"].sum() * traffic_annualization

        transactions_lights = transactions_df_lights["TransactionsDay_Lights"].sum() * traffic_annualization
        transactions_mediumA = transactions_df_medium_A["TransactionsDay_MediumA"].sum() * traffic_annualization
        transactions_mediumB = transactions_df_medium_B["TransactionsDay_MediumB"].sum() * traffic_annualization
        transactions_heavyA = transactions_df_heavy_A["TransactionsDay_HeavyA"].sum() * traffic_annualization

        # We compute the AADT

        aadt_df = yearly_df.groupby(['SegDir'])[["TransactionsDay"]].sum()

        aadt_df_lights = yearly_df.groupby(['SegDir'])[["TransactionsDay_Lights"]].sum()

        gp_traffic_df = yearly_df.groupby(['SegDir'])[["GPVehDay"]].sum()

        corridor_df = yearly_df.groupby(['SegDir'])[["Highway Volume"]].sum()

        total_df = yearly_df.groupby(['SegDir'])[["TotalVeh_hours"]].sum()

        df_lengths = pd.DataFrame(sp["Length"])

        merged_df = pd.merge(aadt_df, df_lengths, on='SegDir')

        merged_df_lights = pd.merge(aadt_df_lights, df_lengths, on='SegDir')

        merged_gp_traffic_df = pd.merge(gp_traffic_df, df_lengths, on='SegDir')

        merged_corridor_df = pd.merge(corridor_df, df_lengths, on='SegDir')

        # Compute product
        merged_df['Weighted'] = merged_df['Length'].values * merged_df["TransactionsDay"].values

        merged_df_lights['Weighted'] = merged_df_lights['Length'].values * merged_df_lights["TransactionsDay_Lights"].values

        merged_gp_traffic_df['Weighted'] = merged_gp_traffic_df['Length'] * merged_gp_traffic_df["GPVehDay"]

        merged_corridor_df['Weighted'] = merged_corridor_df['Length'] * merged_corridor_df["Highway Volume"]

        # Sum weighted values
        total_aadt = (traffic_annualization / year_days) * merged_df['Weighted'].sum() / (merged_df['Length'].sum() / 2)

        total_aadt_lights = (traffic_annualization / year_days) * merged_df_lights['Weighted'].sum() / (merged_df_lights['Length'].sum() / 2)

        traffic_gp = (traffic_annualization / year_days) * merged_gp_traffic_df['Weighted'].sum() / (merged_gp_traffic_df['Length'].sum() / 2)

        gp_ml = total_aadt + traffic_gp

        corridor_pce = (traffic_annualization / year_days) * merged_corridor_df['Weighted'].sum() / (merged_corridor_df['Length'].sum() / 2)

        capture_total = total_aadt / gp_ml

        toll_AADT_mi = total_revenues / (year_days * total_aadt * (merged_df['Length'].sum() / 2))

        toll_AADT_lights = total_revenues_lights / (year_days * total_aadt_lights * (merged_df['Length'].sum() / 2))

        toll_AADT_mediumA = toll_AADT_lights * medium_a_toll_mult

        toll_AADT_mediumB = toll_AADT_lights * medium_b_toll_mult

        toll_AADT_heavyA = toll_AADT_lights * heavy_a_toll_mult

        output_df.loc[len(output_df)] = [
            year, total_revenues, total_revenues_base, total_revenues_dev, total_revenues_dev2x,
            total_revenues_dev3x, total_revenues_dev4x, total_revenues_tdot, total_revenues_tdot2x,
            total_revenues_tdot3x, total_revenues_tdot4x, total_transactions, transactions_lights,
            transactions_mediumA, transactions_mediumB, transactions_heavyA, total_aadt, toll_AADT_mi,
            toll_AADT_lights, toll_AADT_mediumA, toll_AADT_mediumB, toll_AADT_heavyA, capture_total,
            corridor_pce,
        ]

    # Define full range of years to interpolate over
    full_years = pd.DataFrame({"Year": np.arange(int(output_df["Year"].min()), int(output_df["Year"].max()) + 1)})

    # Merge with original to create missing years with NaNs
    merged = pd.merge(full_years, output_df, on="Year", how="left")

    # Interpolate all numeric columns except "Year"
    interpolated = np.log(merged).interpolate(method="linear")

    interpolated = np.exp(interpolated)

    # Copy original column names
    original_columns = list(interpolated.columns)

    # Track how many columns we've inserted to adjust the index
    insert_count = 0

    # Start from index 1 to skip the first column (index 0)
    for i in range(1, len(original_columns)):
        col = original_columns[i]
        new_col_name = f"Var {col} (%)"
        insert_position = i + insert_count + 1  # Adjust position with insert_count
        interpolated[col] = interpolated[col].round(3)
        new_col_val = interpolated[col].pct_change().round(3)
        interpolated.insert(insert_position, new_col_name, new_col_val)
        insert_count += 1

    interpolated.to_excel(file_name)

    return interpolated
