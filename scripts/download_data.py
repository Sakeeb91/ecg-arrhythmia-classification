#!/usr/bin/env python3
"""Download MIT-BIH Arrhythmia Database from PhysioNet."""

import os
import wfdb


def download_mitbih(data_dir: str = './data') -> None:
    """Download MIT-BIH Arrhythmia Database from PhysioNet.

    Args:
        data_dir: Directory to save the database files.
    """
    os.makedirs(data_dir, exist_ok=True)

    print("Downloading MIT-BIH Arrhythmia Database...")
    print("This may take several minutes...")

    wfdb.dl_database('mitdb', data_dir)

    print(f"Download complete. Files saved to: {data_dir}")

    # Verify download
    records = wfdb.get_record_list('mitdb')
    print(f"Downloaded {len(records)} records")


if __name__ == '__main__':
    download_mitbih()
