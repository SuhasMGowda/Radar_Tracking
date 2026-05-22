"""
import pandas as pd
def synchronize_tracking_data(radar_file, gps_file, out_radar_file, out_gps_file):
    print("Loading datasets...")
    df_radar = pd.read_csv(radar_file)
    df_gps = pd.read_csv(gps_file)

    # Set 'time_step' as the index.
    df_radar.set_index('time_step', inplace=True)
    df_gps.set_index('time_step', inplace=True)

    df_radar.columns = ['x_radar', 'y_radar', 'z_radar']
    df_gps.columns = ['x_gps', 'y_gps', 'z_gps']

    # Combine the datasets using an "outer join". 
    df_combined = df_radar.join(df_gps, how='outer')

    print("Interpolating missing data points...")
    df_combined.interpolate(method='index', inplace=True)

    df_combined.dropna(inplace=True)

    valid_radar_timestamps = df_radar.index.intersection(df_combined.index)
    df_combined = df_combined.loc[valid_radar_timestamps]

    print("Formatting and saving to CSV...")
    radar_synced = df_combined[['x_radar', 'y_radar', 'z_radar']].copy()
    radar_synced.columns = ['x', 'y', 'z'] # Rename back to standard

    gps_synced = df_combined[['x_gps', 'y_gps', 'z_gps']].copy()
    gps_synced.columns = ['x', 'y', 'z'] # Rename back to standard

    radar_synced.to_csv(out_radar_file)
    gps_synced.to_csv(out_gps_file)

    print(f"Success! Both files saved with {len(radar_synced)} perfectly matching rows.")

if __name__ == "__main__":
    RADAR_CSV = 'radar_data.csv'
    GPS_CSV = 'gps_data.csv'
    OUTPUT_RADAR = 'radar_synced.csv'
    OUTPUT_GPS = 'gps_synced.csv'
    
    synchronize_tracking_data(RADAR_CSV, GPS_CSV, OUTPUT_RADAR, OUTPUT_GPS)

"""

import pandas as pd

def match_tracking_data(radar_file, gps_file, out_radar_file, out_gps_file):
    print("Loading datasets...")
    df_radar = pd.read_csv(radar_file)
    df_gps = pd.read_csv(gps_file)

    df_radar.set_index('time_step', inplace=True)
    df_gps.set_index('time_step', inplace=True)

    df_radar.columns = ['x_radar', 'y_radar', 'z_radar']
    df_gps.columns = ['x_gps', 'y_gps', 'z_gps']

    df_combined = df_radar.join(df_gps, how='outer')

    print("Dropping unmatched rows (NaNs)...")
    df_combined.dropna(inplace=True)

    print("Formatting and saving to CSV...")
    radar_matched = df_combined[['x_radar', 'y_radar', 'z_radar']].copy()
    radar_matched.columns = ['x', 'y', 'z'] # Revert to standard names

    gps_matched = df_combined[['x_gps', 'y_gps', 'z_gps']].copy()
    gps_matched.columns = ['x', 'y', 'z'] # Revert to standard names

    radar_matched.to_csv(out_radar_file)
    gps_matched.to_csv(out_gps_file)

    print(f"Success! Both files saved with {len(radar_matched)} perfectly matching rows.")

if __name__ == "__main__":
    RADAR_CSV = 'radar_data.csv'
    GPS_CSV = 'gps_data.csv'
    OUTPUT_RADAR = 'radar_matched.csv'
    OUTPUT_GPS = 'gps_matched.csv'
    
    match_tracking_data(RADAR_CSV, GPS_CSV, OUTPUT_RADAR, OUTPUT_GPS)