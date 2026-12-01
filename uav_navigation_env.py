import numpy as np

from gym_pybullet_drones.envs.VelocityAviary import Physics, VelocityAviary
from obstacle_builder import create_box_obstacle
from scenario_loader import load_scenario
from sensors import LidarSensor


class UAVNavigationEnv:

    def __init__(self, 
        scenario_path: str, 
        lidar_config: list, 
        drone_model, 
        pyb_freq: int, 
        ctrl_freq: int, 
        action_freq: int
    ):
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
        self.pybullet_client = self.env.getPyBulletClient()
        self.__create_obstacles()

        self.ctrl_steps_between_actions = ctrl_freq // action_freq

        drone_id  = self.env.getDroneIds()[0]

        self.lidar_config = lidar_config
        self.sensor = LidarSensor(
            self.pybullet_client,
            drone_id,
            self.lidar_config[0],
            self.lidar_config[1],
            self.lidar_config[2],
            self.lidar_config[3]
        )

    
    def reset(self):
        self.env.reset()
        self.pybullet_client = self.env.getPyBulletClient()
        
        self.__create_obstacles()

        self.sensor = LidarSensor(
            self.pybullet_client,
            self.env.getDroneIds()[0],
            self.lidar_config[0],
            self.lidar_config[1],
            self.lidar_config[2],
            self.lidar_config[3]
        )

    def step(self, action):
        observation = None
        for i in range(max(self.ctrl_steps_between_actions, 1)):
            observation, reward, terminated, truncated, info = self.env.step(action)
            current_pos = observation[0, 0:3]
            if current_pos <= self.end_position:
                return 

        if not observation: return
        
        commanded_vel = action[0,:3] * action[0,3]
        
        current_pos = observation[0, 0:3]
        current_quat = observation[0, 3:7]
        current_vel = observation[0, 10:13]
        
        detections = self.sensor.scan(current_pos, current_quat)

        
        

    def __create_obstacles(self):
        
        self.obstacles_ids = []
        for obstacle in self.scenario["obstacles"]:
            obstacle_id = create_box_obstacle(
                self.pybullet_client,
                obstacle["position"],
                obstacle["half_extents"],
                obstacle.get("color", [1.0, 0.0, 0.0, 1.0])
            )
            self.obstacles_ids.append(obstacle_id)