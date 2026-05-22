import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict

# ─── TARGET TRAJECTORY GENERATORS (SPHERICAL COORDINATES - ANGLES IN RADIANS) ─────────────────────

def generate_missile_trajectory_spherical(num_steps: int = 100, dt: float = 1.0) -> np.ndarray:
    """
    Ballistic/cruise missile trajectory in spherical coordinates.
    Features: High speed approach, decreasing range, varying elevation profile.
    
    Returns:
        array of shape (num_steps, 3): [range, azimuth, elevation]
    """
    rng = np.random.default_rng()
    
    trajectory = np.zeros((num_steps, 3), dtype=np.float32)
    
    # Initial position in spherical coordinates
    initial_range = rng.uniform(30000, 60000)  # Start far away (30-60 km)
    initial_azimuth = rng.uniform(0, 2*np.pi)  # Random direction (radians)
    initial_elevation = rng.uniform(np.radians(5), np.radians(15))  # Low initial elevation (radians)
    
    trajectory[0] = [initial_range, initial_azimuth, initial_elevation]
    
    # Missile parameters
    approach_speed = rng.uniform(250, 400)  # m/s (closing speed)
    boost_phase_end = int(num_steps * 0.15)
    terminal_phase_start = int(num_steps * 0.75)
    
    for i in range(1, num_steps):
        prev_range, prev_azm, prev_elv = trajectory[i-1]
        
        if i < boost_phase_end:
            # Boost phase: Climbing while approaching
            range_rate = -approach_speed * 1.0  # Approaching
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))  # Minor direction change
            elevation_rate = rng.uniform(np.radians(0.2), np.radians(0.5))  # Climbing
            
        elif i < terminal_phase_start:
            # Cruise phase: Steady approach at altitude
            range_rate = -approach_speed * 0.9
            azimuth_rate = rng.uniform(np.radians(-0.3), np.radians(0.3))
            elevation_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))  # Maintain altitude
            
        else:
            # Terminal phase: Rapid descent dive
            range_rate = -approach_speed * 1.5
            azimuth_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            elevation_rate = -rng.uniform(np.radians(0.5), np.radians(1.5))  # Diving
        
        # Update spherical coordinates
        new_range = max(100, prev_range + range_rate * dt)
        new_azimuth = (prev_azm + azimuth_rate) % (2*np.pi)
        new_elevation = np.clip(prev_elv + elevation_rate, np.radians(-45), np.radians(45))
        
        trajectory[i] = [new_range, new_azimuth, new_elevation]
        
        # Stop if very close to target
        if new_range < 500:
            trajectory = trajectory[:i+1]
            break
    
    return trajectory

def generate_drone_trajectory_spherical(num_steps: int = 100, dt: float = 1.0) -> np.ndarray:
    """
    Small UAV/drone trajectory with loitering patterns.
    Features: Medium range, frequent direction changes, altitude variations.
    """
    rng = np.random.default_rng()
    
    trajectory = np.zeros((num_steps, 3), dtype=np.float32)
    
    # Initial position
    initial_range = rng.uniform(8000, 20000)  # 8-20 km
    initial_azimuth = rng.uniform(0, 2*np.pi)
    initial_elevation = rng.uniform(np.radians(5), np.radians(25))  # Low to medium elevation (radians)
    
    trajectory[0] = [initial_range, initial_azimuth, initial_elevation]
    
    segment_end = 0
    maneuver_type = None
    max_speed = 25.0  # m/s
    
    for i in range(1, num_steps):
        prev_range, prev_azm, prev_elv = trajectory[i-1]
        
        if i >= segment_end:
            # Choose new maneuver
            duration = rng.integers(5, 20)
            segment_end = min(num_steps, i + duration)
            
            maneuvers = ["loiter", "approach", "retreat", "circle", "climb", "descend"]
            weights = [0.30, 0.20, 0.10, 0.20, 0.10, 0.10]
            maneuver_type = rng.choice(maneuvers, p=weights)
        
        if maneuver_type == "loiter":
            range_rate = rng.uniform(-5, 5)
            azimuth_rate = rng.uniform(np.radians(-2), np.radians(2))
            elevation_rate = rng.uniform(np.radians(-0.3), np.radians(0.3))
            
        elif maneuver_type == "approach":
            range_rate = -rng.uniform(10, max_speed)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            
        elif maneuver_type == "retreat":
            range_rate = rng.uniform(10, max_speed)
            azimuth_rate = rng.uniform(np.radians(-1), np.radians(1))
            elevation_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            
        elif maneuver_type == "circle":
            range_rate = rng.uniform(-3, 3)
            azimuth_rate = rng.uniform(np.radians(1), np.radians(3))  # Circling
            elevation_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))
            
        elif maneuver_type == "climb":
            range_rate = rng.uniform(-5, 5)
            azimuth_rate = rng.uniform(np.radians(-1), np.radians(1))
            elevation_rate = rng.uniform(np.radians(0.3), np.radians(0.8))
            
        elif maneuver_type == "descend":
            range_rate = rng.uniform(-5, 5)
            azimuth_rate = rng.uniform(np.radians(-1), np.radians(1))
            elevation_rate = -rng.uniform(np.radians(0.3), np.radians(0.8))
        
        # Update spherical coordinates
        new_range = np.clip(prev_range + range_rate * dt, 2000, 30000)
        new_azimuth = (prev_azm + azimuth_rate) % (2*np.pi)
        new_elevation = np.clip(prev_elv + elevation_rate, np.radians(2), np.radians(35))
        
        trajectory[i] = [new_range, new_azimuth, new_elevation]
    
    return trajectory

def generate_aircraft_trajectory_spherical(num_steps: int = 100, dt: float = 1.0) -> np.ndarray:
    """
    Commercial/transport aircraft trajectory.
    Features: Far range, steady flight, gradual heading changes.
    """
    rng = np.random.default_rng()
    
    trajectory = np.zeros((num_steps, 3), dtype=np.float32)
    
    # Initial position - far away, high altitude
    initial_range = rng.uniform(50000, 100000)  # 50-100 km
    initial_azimuth = rng.uniform(0, 2*np.pi)
    initial_elevation = rng.uniform(np.radians(15), np.radians(35))  # High elevation angle (radians)
    
    trajectory[0] = [initial_range, initial_azimuth, initial_elevation]
    
    cruise_speed = rng.uniform(200, 280)  # m/s
    segment_end = 0
    maneuver_type = "straight"
    
    for i in range(1, num_steps):
        prev_range, prev_azm, prev_elv = trajectory[i-1]
        
        if i >= segment_end:
            duration = rng.integers(20, 60)
            segment_end = min(num_steps, i + duration)
            
            maneuvers = ["straight", "turn_left", "turn_right", "approach", "maintain"]
            weights = [0.40, 0.15, 0.15, 0.20, 0.10]
            maneuver_type = rng.choice(maneuvers, p=weights)
        
        if maneuver_type == "straight":
            range_rate = -rng.uniform(cruise_speed * 0.3, cruise_speed * 0.5)
            azimuth_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))
            elevation_rate = rng.uniform(np.radians(-0.05), np.radians(0.05))
            
        elif maneuver_type == "turn_left":
            range_rate = -rng.uniform(cruise_speed * 0.3, cruise_speed * 0.4)
            azimuth_rate = -rng.uniform(np.radians(0.3), np.radians(0.8))
            elevation_rate = rng.uniform(np.radians(-0.05), np.radians(0.05))
            
        elif maneuver_type == "turn_right":
            range_rate = -rng.uniform(cruise_speed * 0.3, cruise_speed * 0.4)
            azimuth_rate = rng.uniform(np.radians(0.3), np.radians(0.8))
            elevation_rate = rng.uniform(np.radians(-0.05), np.radians(0.05))
            
        elif maneuver_type == "approach":
            range_rate = -cruise_speed * 0.6
            azimuth_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            elevation_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))
            
        elif maneuver_type == "maintain":
            range_rate = rng.uniform(-20, 20)
            azimuth_rate = rng.uniform(np.radians(-0.3), np.radians(0.3))
            elevation_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))
        
        # Update spherical coordinates
        new_range = max(5000, prev_range + range_rate * dt)
        new_azimuth = (prev_azm + azimuth_rate) % (2*np.pi)
        new_elevation = np.clip(prev_elv + elevation_rate, np.radians(10), np.radians(40))
        
        trajectory[i] = [new_range, new_azimuth, new_elevation]
    
    return trajectory

def generate_fighter_jet_trajectory_spherical(num_steps: int = 100, dt: float = 1.0) -> np.ndarray:
    """
    Fighter jet with aggressive maneuvers.
    Features: High speed, rapid direction changes, varying altitudes.
    """
    rng = np.random.default_rng()
    
    trajectory = np.zeros((num_steps, 3), dtype=np.float32)
    
    # Initial position
    initial_range = rng.uniform(15000, 40000)  # 15-40 km
    initial_azimuth = rng.uniform(0, 2*np.pi)
    initial_elevation = rng.uniform(np.radians(10), np.radians(30))
    
    trajectory[0] = [initial_range, initial_azimuth, initial_elevation]
    
    max_speed = rng.uniform(300, 500)  # m/s (Mach 0.9-1.5)
    segment_end = 0
    maneuver_type = None
    
    for i in range(1, num_steps):
        prev_range, prev_azm, prev_elv = trajectory[i-1]
        
        if i >= segment_end:
            duration = rng.integers(5, 15)
            segment_end = min(num_steps, i + duration)
            
            maneuvers = ["attack_run", "evasive", "climb", "dive", "barrel_roll", "orbit"]
            weights = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]
            maneuver_type = rng.choice(maneuvers, p=weights)
        
        if maneuver_type == "attack_run":
            range_rate = -rng.uniform(max_speed * 0.7, max_speed)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = rng.uniform(np.radians(-0.3), np.radians(0.3))
            
        elif maneuver_type == "evasive":
            range_rate = rng.uniform(-max_speed * 0.3, max_speed * 0.3)
            azimuth_rate = rng.uniform(np.radians(-5), np.radians(5))  # Rapid turns
            elevation_rate = rng.uniform(np.radians(-2), np.radians(2))
            
        elif maneuver_type == "climb":
            range_rate = -rng.uniform(max_speed * 0.3, max_speed * 0.5)
            azimuth_rate = rng.uniform(np.radians(-1), np.radians(1))
            elevation_rate = rng.uniform(np.radians(1), np.radians(3))
            
        elif maneuver_type == "dive":
            range_rate = -rng.uniform(max_speed * 0.6, max_speed * 0.9)
            azimuth_rate = rng.uniform(np.radians(-1), np.radians(1))
            elevation_rate = -rng.uniform(np.radians(1), np.radians(3))
            
        elif maneuver_type == "barrel_roll":
            range_rate = -rng.uniform(max_speed * 0.3, max_speed * 0.5)
            azimuth_rate = rng.uniform(np.radians(-3), np.radians(3))
            elevation_rate = rng.uniform(np.radians(-1.5), np.radians(1.5))
            
        elif maneuver_type == "orbit":
            range_rate = rng.uniform(-50, 50)
            azimuth_rate = rng.uniform(np.radians(2), np.radians(5))
            elevation_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
        
        # Update spherical coordinates
        new_range = np.clip(prev_range + range_rate * dt, 3000, 60000)
        new_azimuth = (prev_azm + azimuth_rate) % (2*np.pi)
        new_elevation = np.clip(prev_elv + elevation_rate, np.radians(5), np.radians(50))
        
        trajectory[i] = [new_range, new_azimuth, new_elevation]
    
    return trajectory

def generate_helicopter_trajectory_spherical(num_steps: int = 100, dt: float = 1.0) -> np.ndarray:
    """
    Helicopter with hover capability and low-altitude maneuvers.
    Features: Low speed, frequent hovering, low altitude operations.
    """
    rng = np.random.default_rng()
    
    trajectory = np.zeros((num_steps, 3), dtype=np.float32)
    
    # Initial position - closer range, low altitude
    initial_range = rng.uniform(3000, 12000)  # 3-12 km
    initial_azimuth = rng.uniform(0, 2*np.pi)
    initial_elevation = rng.uniform(np.radians(5), np.radians(20))  # Low elevation (radians)
    
    trajectory[0] = [initial_range, initial_azimuth, initial_elevation]
    
    max_speed = rng.uniform(40, 80)  # m/s
    segment_end = 0
    maneuver_type = None
    
    for i in range(1, num_steps):
        prev_range, prev_azm, prev_elv = trajectory[i-1]
        
        if i >= segment_end:
            duration = rng.integers(8, 25)
            segment_end = min(num_steps, i + duration)
            
            maneuvers = ["hover", "forward", "lateral", "climb", "descend", "orbit"]
            weights = [0.30, 0.25, 0.15, 0.10, 0.10, 0.10]
            maneuver_type = rng.choice(maneuvers, p=weights)
        
        if maneuver_type == "hover":
            range_rate = rng.uniform(-2, 2)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = rng.uniform(np.radians(-0.1), np.radians(0.1))
            
        elif maneuver_type == "forward":
            range_rate = -rng.uniform(20, max_speed)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            
        elif maneuver_type == "lateral":
            range_rate = rng.uniform(-20, 20)
            azimuth_rate = rng.uniform(np.radians(-2), np.radians(2))
            elevation_rate = rng.uniform(np.radians(-0.2), np.radians(0.2))
            
        elif maneuver_type == "climb":
            range_rate = rng.uniform(-10, 10)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = rng.uniform(np.radians(0.3), np.radians(1.0))
            
        elif maneuver_type == "descend":
            range_rate = rng.uniform(-10, 10)
            azimuth_rate = rng.uniform(np.radians(-0.5), np.radians(0.5))
            elevation_rate = -rng.uniform(np.radians(0.3), np.radians(1.0))
            
        elif maneuver_type == "orbit":
            range_rate = rng.uniform(-10, 10)
            azimuth_rate = rng.uniform(np.radians(1), np.radians(3))
            elevation_rate = rng.uniform(np.radians(-0.3), np.radians(0.3))
        
        # Update spherical coordinates
        new_range = np.clip(prev_range + range_rate * dt, 1000, 20000)
        new_azimuth = (prev_azm + azimuth_rate) % (2*np.pi)
        new_elevation = np.clip(prev_elv + elevation_rate, np.radians(3), np.radians(30))
        
        trajectory[i] = [new_range, new_azimuth, new_elevation]
    
    return trajectory

# ─── MEASUREMENT ERROR MODELS ─────────────────────────────────────────────────

def add_radar_errors(range_val: float, azimuth: float, elevation: float) -> Tuple[float, float, float]:
    """
    Add realistic radar measurement errors based on range-dependent accuracy.
    
    Typical radar errors:
    - Range: 5-50m depending on distance
    - Azimuth: 0.1-1.0 degrees (converted to radians)
    - Elevation: 0.1-1.5 degrees (converted to radians)
    """
    # Range error increases with distance
    range_error_std = 10.0 + (range_val / 10000.0) * 20.0  # 10-30m typical
    range_error = np.random.normal(0, range_error_std)
    
    # Angular errors (in radians)
    azimuth_error_std = np.radians(np.random.uniform(0.1, 0.5))  # radians
    elevation_error_std = np.radians(np.random.uniform(0.1, 0.8))  # radians
    
    azimuth_error = np.random.normal(0, azimuth_error_std)
    elevation_error = np.random.normal(0, elevation_error_std)
    
    noisy_range = max(0, range_val + range_error)
    noisy_azimuth = (azimuth + azimuth_error) % (2*np.pi)
    noisy_elevation = np.clip(elevation + elevation_error, np.radians(-90), np.radians(90))
    
    return noisy_range, noisy_azimuth, noisy_elevation

# ─── BATCH GENERATION LOGIC ───────────────────────────────────────────────────

def generate_batch_datasets(
    num_train: int = 4000,
    num_test: int = 1000,
    target_distribution: Dict[str, float] = None
):
    """
    Generate training and testing datasets for multiple target types.
    Trajectories are generated directly in spherical coordinates.
    Saves only: time, range, elevation (radians), azimuth (radians)
    
    Args:
        num_train: Number of training trajectories
        num_test: Number of testing trajectories
        target_distribution: Dictionary with target type probabilities
    """
    if target_distribution is None:
        target_distribution = {
            "missile": 0.15,
            "drone": 0.30,
            "aircraft": 0.25,
            "fighter_jet": 0.15,
            "helicopter": 0.15
        }
    
    # Create directory structure
    directories = [
        "Data/Train/Ground_Truth",
        "Data/Train/Measurements",
        "Data/Test/Ground_Truth",
        "Data/Test/Measurements"
    ]
    
    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)
    
    target_generators = {
        "missile": generate_missile_trajectory_spherical,
        "drone": generate_drone_trajectory_spherical,
        "aircraft": generate_aircraft_trajectory_spherical,
        "fighter_jet": generate_fighter_jet_trajectory_spherical,
        "helicopter": generate_helicopter_trajectory_spherical
    }
    
    target_types = list(target_distribution.keys())
    target_probs = list(target_distribution.values())
    
    def generate_dataset(num_files: int, dataset_type: str):
        """Helper function to generate either train or test dataset."""
        print(f"\nGenerating {num_files} {dataset_type} trajectories...")
        
        gt_dir = f"Data/{dataset_type}/Ground_Truth"
        meas_dir = f"Data/{dataset_type}/Measurements"
        
        stats = {target: 0 for target in target_types}
        
        for i in range(1, num_files + 1):
            # Randomly select target type
            target_type = np.random.choice(target_types, p=target_probs)
            stats[target_type] += 1
            
            # Random trajectory length (time steps)
            num_steps = np.random.randint(50, 201)
            
            # Generate trajectory directly in spherical coordinates
            trajectory_spherical = target_generators[target_type](num_steps=num_steps, dt=1.0)
            actual_steps = len(trajectory_spherical)
            
            # Extract spherical coordinates
            time_arr = np.arange(actual_steps, dtype=np.float32)
            range_arr = trajectory_spherical[:, 0]
            azm_arr = trajectory_spherical[:, 1]
            elv_arr = trajectory_spherical[:, 2]
            
            # Create measurement arrays with errors
            range_meas = np.zeros(actual_steps, dtype=np.float32)
            azm_meas = np.zeros(actual_steps, dtype=np.float32)
            elv_meas = np.zeros(actual_steps, dtype=np.float32)
            
            for j in range(actual_steps):
                # Add measurement errors
                range_meas[j], azm_meas[j], elv_meas[j] = add_radar_errors(
                    range_arr[j], azm_arr[j], elv_arr[j]
                )
            
            # Create DataFrames with only: time, range, elevation, azimuth
            df_gt = pd.DataFrame({
                'time': time_arr,
                'range': range_arr,
                'elevation': elv_arr,
                'azimuth': azm_arr
            })
            
            df_meas = pd.DataFrame({
                'time': time_arr,
                'range': range_meas,
                'elevation': elv_meas,
                'azimuth': azm_meas
            })
            
            # Save to CSV with target type prefix
            filename = f"{target_type}_{i:05d}.csv"
            df_gt.to_csv(os.path.join(gt_dir, filename), index=False)
            df_meas.to_csv(os.path.join(meas_dir, filename), index=False)
            
            if i % 500 == 0:
                print(f"  -> Generated {i}/{num_files} files (Type: {target_type}, Steps: {actual_steps})")
        
        print(f"\n{dataset_type.capitalize()} dataset statistics:")
        for target, count in stats.items():
            percentage = (count / num_files) * 100
            print(f"  {target:12s}: {count:4d} ({percentage:5.2f}%)")
    
    # Generate training dataset
    generate_dataset(num_train, "Train")
    
    # Generate testing dataset
    generate_dataset(num_test, "Test")
    
    print("\n" + "="*70)
    print("Data generation complete!")
    print("="*70)
    print(f"Training Ground Truth:  ./Data/Train/Ground_Truth/")
    print(f"Training Measurements:  ./Data/Train/Measurements/")
    print(f"Testing Ground Truth:   ./Data/Test/Ground_Truth/")
    print(f"Testing Measurements:   ./Data/Test/Measurements/")
    print("\nColumns saved: time, range, elevation (radians), azimuth (radians)")
    print("="*70)

# ─── MAIN EXECUTION ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Generate datasets with custom distribution
    # Adjust these numbers based on your needs
    generate_batch_datasets(
        num_train=1000,  # Number of training samples
        num_test=200,   # Number of test samples
        target_distribution={
            "missile": 0.15,      # 15% missiles
            "drone": 0.30,        # 30% drones
            "aircraft": 0.20,     # 20% aircraft
            "fighter_jet": 0.20,  # 20% fighter jets
            "helicopter": 0.15    # 15% helicopters
        }
    )