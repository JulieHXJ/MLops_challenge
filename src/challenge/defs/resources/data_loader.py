"""Helpers for loading raw material CSV files into a consolidated DataFrame."""

import glob
import os

import pandas as pd


def read_single_material_file(file_path: str) -> pd.DataFrame:
    """
    Read one material CSV file and convert it into one material-level row.
    """

    data = pd.read_csv(file_path)

    data = data.T
    data.columns = data.iloc[0]
    data = data.drop(data.index[0])

    data = data.reset_index(drop=True)
    
    # source file name
    # data["source_file"] = os.path.basename(file_path)

    return data


def read_and_consolidate_data(folder: str) -> pd.DataFrame:
    """Read all material CSV files in `folder` and return a consolidated DataFrame."""
    csv_files = sorted(glob.glob(os.path.join(folder, "material*.csv")))

    all_materials = []

    for file_path in csv_files:
        try:
            material_data = read_single_material_file(file_path)
            all_materials.append(material_data)

        except Exception as e:
            raise RuntimeError(
                f"Error occurred while processing file {file_path}: {e}"
            ) from e

    main_data = pd.concat(all_materials, ignore_index=True)
    main_data = main_data.reset_index(drop=True)

    return main_data