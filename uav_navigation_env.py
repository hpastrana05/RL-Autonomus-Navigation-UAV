import numpy as np

from gym_pybullet_drones.envs.VelocityAviary import Physics, VelocityAviary
from scenario_loader import load_scenario
from sensors import LidarSensor


class UAVNavigationEnv:

    def __init__(self, scenario_path, lidar, drone_model, pyb_freq, ctrl_freq, action_freq):
        self.scenario = load_scenario(scenario_path)

        initial_position = np.array([self.scenario["start"]["position"]])
        initial_orientation = np.array([self.scenario["start"]["orientation"]])
        self.end_position = np.array(self.scenario["end"])
        
        self.env = VelocityAviary(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_position,
            initial_rpys=initial_orientation,
            physics=Physics.PYB,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=False
        )

        self.pybullet_client = self.env.getPyBulletClient

        drone_id  = self.env.getDroneIds()[0]

        #self.sensor = LidarSensor(self.pybullet_client, drone_id, )