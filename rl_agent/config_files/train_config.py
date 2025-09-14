rank = -1  # 每个子进程的id，在train.py中分别进行赋值
num_processes = [1, 0]  # 子进程数，一个gpu上跑两个子进程

THROTTLE_CONTROL = {
    0: [0, 0],
    1: [0, 1],
    2: [0.6, 0]
}

STEER_CONTROL = {
    0: -8. / 16., 1: -7. / 16., 2: -6. / 16., 3: -5. / 16., 4: -4. / 16.,
    5: -3. / 16., 6: -2. / 16., 7: -1. / 16., 8: 0.0, 9: 1. / 16.,
    10: 2. / 16., 11: 3. / 16., 12: 4. / 16., 13: 5. / 16., 14: 6. / 16.,
    15: 7. / 16., 16: 8. / 16., 17: 9. / 16, 18: -9. / 16, 19: 10. / 16,
    20: -10. / 16, 21: 11. / 16, 22: -11. / 16, 23: 12. / 16., 24: -12. / 16.,
    25: 13. / 16, 26: -13. / 16., 27: 14. / 16., 28: -14. / 16., 29: 15. / 16.,
    30: -15. / 16., 31: 1., 32: -1.
}

# train.py使用的参数
lr = 3e-4  # 学习率  3e-4
left_lr = 3e-4
right_lr = 3e-4
straight_lr = 3e-4
follow_lr = 3e-4
root_path = "result"  # 存放结果的根目录
# todo：将该值改为0.5，原始为250
max_grad_norm = 0.5  # 防止梯度爆炸的梯度裁剪阈值
# todo：预训练模型路径
model_path = ''  #
# todo：预训练优化器路径
optimizer_path = ''
config_model_path = 'model.pth'  # 固定不变
freeze_model = []  # 冻结的命令网络，0：左转；1：右转；2：路口直行；3：沿道路行驶
freeze_steer = False  # 车辆学习启动和刹车时，将follow的横向网络也进行冻结，专注训练纵向网络

# carla_core配置参数
host = "localhost"
port = [8010, 8020, 8030, 8040]  # 同时
client_timeout = 60
town = ["Town01"] * 4
frame_rate = 20.  # 同步模式的帧率，控制两次tick之间的模拟时间步长, 最小为10
data_save_freq = 5
timeout = 300  # tick用的超时，默认为10，因此使用了多进程，这里将它调大，如果固定时间内客户端没有tick服务器，服务器将冻结
scene_difficulty = [0, 0, 0, 0]  # 场景难度 Town01：0为空、1为中等（车辆20，行人50）、2为困难（车辆100，行人200）、3为训练（车辆110）Town02：0为空、1为中等（车辆15，行人50）、2为困难（车辆70，行人150）
weather_option = 0  # 0是单一天气、1是训练天气（4种）、2是测试天气（2种）
training = True  # 用于选择路线索引器
# 注意debug=1画的路线，摄像头可以捕获到，因此训练时不要可视化。
debug = 0  # debug模式，在路线场景类中使用，0为非debug模式，1(画路线)，2(既画路线也画路线场景的触发点和场景名称，同时pytree也处于debug模式)
center_point_deviation = False  # 是否设置起始点的路线偏离，测试不需要。概率为1
routes = ['rl_env/nocrash_route/Nocrash_left_turn_route_init.xml',  # rl_env/nocrash_route/Nocrash_left_turn_route_init.xml
          'rl_env/nocrash_route/Nocrash_right_turn_route_init.xml',  # rl_env/nocrash_route/Nocrash_right_turn_route_init.xml
          'rl_env/nocrash_route/Nocrash_straight_turn_route_init.xml',  # rl_env/nocrash_route/Nocrash_straight_turn_route_init.xml
          'rl_env/nocrash_route/Nocrash_Town01_xiugai.xml']  # rl_env/nocrash_route/Nocrash_Town01_xiugai.xml
scenarios = ['rl_env/nocrash_scenarios/empty_scenario.json',  # rl_env/nocrash_scenarios/follow_lane_nocrash_scenarios/Town01
             'rl_env/nocrash_scenarios/empty_scenario.json',
             'rl_env/nocrash_scenarios/empty_scenario.json',
             'rl_env/nocrash_scenarios/empty_scenario.json']
sensor_list = [
    {
        'type': 'sensor.camera.rgb',
        'x': -1.5, 'y': 0.0, 'z': 2.0,
        'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
        'width': 1024, 'height': 256, 'fov': 110,
        'id': 'rgb'
    },
    {
          'type': 'sensor.lidar.ray_cast',
          'x': 0.0,
          'y': 0.0,
          'z': 2.5,
          'roll': 0.0,
          'pitch': 0.0,
          'yaw': -90.0,
          'rotation_frequency': 10,
          'id': 'lidar'
    },
    {
        'type': 'sensor.other.imu',
        'x': 0.0, 'y': 0.0, 'z': 0.0,
        'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
        'sensor_tick': 0.05,
        'id': 'imu'
    },
    {
        'type': 'sensor.other.gnss',
        'x': 0.0, 'y': 0.0, 'z': 0.0,
        'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
        'sensor_tick': 0.01,
        'id': 'gps'
    },
    {
        'type': 'sensor.speedometer',
        'reading_frequency': 20,
        'id': 'speed'
    },
    {
        'type': 'sensor.other.obstacle',
        'x': 0.0, 'y': 0.0, 'z': 0.0,
        'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
        'id': 'obstacle'
    },
]

# worker.py使用的参数
# todo：修改ppo_epoch，原始为4
ppo_epoch = 10  # 一次episode训练几个epoch，epoch的次数越多，利用能力越好，探索能力越差
# todo：修改num_step，原始为200
num_steps = 512  # 一个episode运行多少步,因为我要保存的特征图的shape很大，所以这里调整为256
average_completion_ratio_path = ''  # 在worker.py中赋值，这里不需要赋值
camera_switch = False  # 显示相机图像，貌似会影响训练速度，正式训练不使用

# experiment.py中使用的独有参数
target_speed = 7.  # 目标速度  7
min_speed = 5.  # 最小速度  5
max_speed = 9.  # 最大速度  9
turn_target_speed = 5.  # 转弯时的目标速度
turn_min_speed = 3.  # 转弯时的最小速度
turn_max_speed = 7.  # 转弯时的最大速度
max_degree = 2.5  # 最大角度  原来90.0
max_distance = 1.  # 偏移的最大距离
max_angular_velocity = 1  # 沿车道行驶的最大角速度
traffic_light_signal = False  # 是否考虑红绿灯控制信号
lidar_seq_len = 6  # lidar使用的帧数
action_exe_step = 2  # 动作执行的步数，例如仿真器的频率为20Hz，每两步决策一次，则决策频率为10Hz

# agent.py中使用的参数
command_num = 4  # 命令的数量
# todo：将value_coeff改为0.5，原始为0.05
value_coeff = 0.5  # value损失函数的系数
actor_coeff = 1.  # action损失函数的系数
ent_coeff = 0.01  # ent损失函数的系数
# todo:将clip改为0.2，应该收敛的速度会加快点，原始为0.1
clip = 0.1  # 0.1应该能保证actor网络更新的稳定性，可以在训练初期使用0.2，然后训练差不多微调时改为0.2
feature_dims = 515  # 潜在变量的维度大小, 图像的维度为512，测量维度为18
enable_visualize = False  # 用于可视化的开关，感知模型的可视化
vis_save_path = 'vis_result'

# 特权信息设置
use_privileged_info = True  # 是否为critic网络使用GRU预测的特权信息

# model.py使用的参数
path_to_conf_file = 'rl_agent/perception_model/checkpoint'  # 感知模型参数的路径
hidden_dim = 128  # Actor-Critic的隐藏层的个数
steer_num_output = len(STEER_CONTROL)  # 横向的离散动作个数
throttle_num_output = len(THROTTLE_CONTROL)  # 纵向的离散动作个数

# buffer.py使用的参数
# todo：mini_batch_size，原始为100
mini_batch_size = 128
gamma = 0.99  # 折扣因子gamma
lamda = 0.95  # gae中的lamda
