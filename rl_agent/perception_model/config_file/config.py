import os
import re


class GlobalConfig:
  """
  Config class that contains all the hyperparameters needed to build any model.
  """

  def __init__(self):
    """ base architecture configurations """
    # -----------------------------------------------------------------------------
    # Sensor config
    # -----------------------------------------------------------------------------
    self.lidar_pos = [0.0, 0.0, 2.5]  # x, y, z mounting position of the LiDAR
    self.lidar_rot = [0.0, 0.0, -90.0]  # Roll Pitch Yaw of LiDAR in degree
    self.lidar_rotation_frequency = 10  # Number of Hz at which the Lidar operates
    self.lidar_points_per_second = 600000  # Number of points the LiDAR generates per second. # Change in proportion to the rotation frequency.
    self.camera_pos = [-1.5, 0.0, 2.0]  # x, y, z mounting position of the camera
    self.camera_rot_0 = [0.0, 0.0, 0.0]  # Roll Pitch Yaw of camera 0 in degree
    self.camera_width = 1024  # Camera width in pixel during data collection
    self.camera_height = 256  # Camera height in pixel during data collection
    self.camera_fov = 110

    # -----------------------------------------------------------------------------
    # Mask config
    # -----------------------------------------------------------------------------
    self.bev_token_dropout: float = 0.0
    self.extra_token_dropout: float = 0.0

    # -----------------------------------------------------------------------------
    # Dataloader
    # -----------------------------------------------------------------------------
    self.seq_len = 1  # input timesteps，使用时序lidar则固定是1
    # use different seq len for image and lidar
    self.img_seq_len = 1  # 使用时序雷达则固定是1
    self.lidar_seq_len = 1
    # Number of initial frames to skip during data loading,数据集的频率是4FPS
    self.carla_fps = 20  # Simulator Frames per second
    self.data_save_freq = 5  # Every data_save_freq frame the data is stored during training set to one for backwards compatibility. Released dataset was collected with 5
    self.skip_first = int(2.5 * self.carla_fps) // self.data_save_freq  # ==10,忽略前10帧
    self.pred_len = int(2.0 * self.carla_fps) // self.data_save_freq
    # Width and height of the LiDAR grid that the point cloud is voxelized into.
    self.lidar_resolution_width = 256
    self.lidar_resolution_height = 256
    self.num_lidar_hits_for_detection = 7  # Number of LiDAR hits a bounding box needs for it to be a valid label
    self.pixels_per_meter = 4.0  # How many pixels make up 1 meter. 1 / pixels_per_meter = size of pixel in meters
    self.hist_max_per_pixel = 5  # Max number of LiDAR points per pixel in voxelized LiDAR
    self.lidar_split_height = 0.2  # Height at which the LiDAR points are split into the 2 channels. Is relative to lidar_pos[2]
    self.realign_lidar = True  # 这个应该是多帧激光雷达输入要使用的，重新对齐多帧激光雷达，使其全部位于同一坐标系下
    self.use_ground_plane = False  # 是否使用地面（below）的lidar图层
    # 将64×64的范围的激光雷达点转换为网格图 Max and minimum LiDAR ranges used for voxelization
    self.min_x = -32
    self.max_x = 32
    self.min_y = -32
    self.max_y = 32
    # 用于筛选bb
    self.min_z = -4
    self.max_z = 4
    self.min_z_projection = -10
    self.max_z_projection = 14
    # 将目标速度分箱为独热向量。
    self.target_speed_walker = 2.0  # 附近有行人时应限速
    self.target_speed_slow = 5.0  # 路口速度, m/s
    self.target_speed_fast = 8.0  # 路口外速度, m/s
    self.target_speed_bins = [
        self.target_speed_walker + 0.1, self.target_speed_slow + 0.1, self.target_speed_fast + 0.1
    ]
    # 索引 0 是刹车动作
    self.target_speeds = [0.0, self.target_speed_walker, self.target_speed_slow, self.target_speed_fast]
    # 角度仓阈值
    self.angle_bins = [-0.375, -0.125, 0.125, 0.375]
    # 离散转向角
    self.angles = [-0.5, -0.25, 0.0, 0.25, 0.5]
    # 是否估计类别权重或使用配置中的默认值。
    self.estimate_class_distributions = False
    self.estimate_semantic_distribution = False
    # 应用于交叉熵损失的类权重
    # 根据 v07 所有数据集计算
    self.target_speed_weights = [0.866605263873406, 7.4527377240841775, 1.2281629310898465, 0.5269622904065803]
    self.angle_weights = [
        204.25901201602136, 7.554315623148331, 0.21388916461734406, 5.476446162657503, 207.86684782608697
    ]
    # 语义分割分布
    self.semantic_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    self.bev_semantic_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    # -----------------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------------
    self.local_rank = -999
    self.id = 'transfuser'  # Unique experiment identifier.
    self.epochs = 31  # Number of epochs to train
    self.batch_size = 32  # Batch size used during training
    self.logdir = ''  # Directory to log data to.
    self.load_file = None  # File to continue training from
    self.setting = 'all'  # Setting used for training
    self.root_dir = ''  # Dataset root dir
    self.parallel_training = 1  # Whether training was done in parallel
    self.val_every = 2  # Validation frequency in epochs
    self.zero_redundancy_optimizer = 1  # Whether zero_redundancy_optimizer was used during training
    self.detect_boxes = 1  # Whether to use the bounding box auxiliary task
    self.train_sampling_rate = 1  # We train on every n th sample on the route
    self.augment_percentage = 0.5  # Probability of the augmented sample being used.
    self.learn_origin = 1  # 是否学习航点的原点或使用 0 / 0
    self.augment = 1  # Whether to use rotation and translation augmentation，是否使用数据集中的增强数据
    self.sync_batch_norm = False  # If this is true we convert the batch norms, to synced bach norms.Whether batch norm was synchronized between GPUs
    self.train_debug_save_freq = 1  # At which interval to save debug files to disk during training
    self.backbone = 'transFuser'  # Vision backbone architecture used
    self.use_velocity = 1  # 是否使用速度作为网络的输入
    self.image_architecture = 'regnety_032'  # Image architecture used in the backbone regnety_016
    self.lidar_architecture = 'regnety_032'  # LiDAR architecture used in the backbone regnety_032 resnet18
    self.use_controller_input_prediction = True
    self.use_label_smoothing = False  # Whether to use label smoothing in the classification losses
    self.label_smoothing_alpha = 0.1  # Label smoothing applied to the cross entropy losses
    # Optimization
    self.lr = 0.0003  # learning rate
    self.use_focal_loss = False
    # 焦点损失的超参数 Gamma
    self.focal_loss_gamma = 2.0
    self.multi_step_lr_decay = 0.1  # Learning rate decay, applied when using multi-step scheduler
    # When to reduce the learning rate for the first and second  time
    self.schedule_reduce_epoch_01 = 30
    self.schedule_reduce_epoch_02 = 40
    self.use_cosine_schedule = False  # Whether to use a cosine schedule instead of the linear one.
    self.cosine_t0 = 1  # Epoch of the first restart
    self.cosine_t_mult = 2  # Multiplier applied to t0 after every restart
    # Weights applied to each of these losses, when combining them
    self.detailed_loss_weights = {
        'loss_wp': 1.0,
        'loss_target_speed': 1.0,
        'loss_checkpoint': 1.0,
        'loss_semantic': 1.0,
        'loss_bev_semantic': 1.0,
        'loss_depth': 1.0,
        'loss_center_heatmap': 1.0,
        'loss_wh': 1.0,
        'loss_offset': 1.0,
        'loss_yaw_class': 1.0,
        'loss_yaw_res': 1.0,
        'loss_velocity': 1.0,
        'loss_brake': 1.0,
        'loss_forcast': 0.2,
        'loss_selection': 0.0,
    }
    # NOTE currently leads to inf gradients do not use!
    self.use_amp = 0  # Whether to use automatic mixed precision during training.
    self.use_grad_clip = 0  # Whether to clip the gradients
    self.grad_clip_max_norm = 1.0  # Max value for the gradients if gradient clipping is used.
    self.use_color_aug = 1  # Whether to apply image color based augmentations  仅使用颜色增强
    self.color_aug_prob = 0.5  # With which probability to apply the different image color augmentations.
    self.use_cutout = False  # Whether to use cutout as a data augmentation technique during training. 随机裁剪，由于像红绿灯等重要的几个像素不能被去除，所以这里不使用随机裁剪
    self.lidar_aug_prob = 1.0  # Probability with which data augmentation is applied to the LiDAR image.
    self.freeze_backbone = False  # Whether to freeze the image backbone during training. Useful for 2 stage training.
    self.learn_multi_task_weights = False  # Whether to learn the multi-task weights
    self.use_bev_semantic = True  # Whether to use bev semantic segmentation as auxiliary loss for training.
    self.use_depth = True  # Whether to use depth prediction as auxiliary loss for training.
    self.num_repetitions = 3  # How many repetitions of the dataset we train with.
    # 从加载的epoch开始同时也会继承上次的优化器和学习率调度器的参数
    self.continue_epoch = True  # Whether to continue the training from the loaded epoch or from 0.
    self.smooth_route = True  # 是否使用样条曲线平滑路线点。
    self.use_speed_weights = True  # 是否对目标速度等级进行加权
    # 优化器分组无法使用
    self.use_optim_groups = False  # Whether to use optimizer groups to exclude some parameters from weight decay
    self.weight_decay = 0.01  # Weight decay coefficient used during training
    self.use_plant_labels = False  # 是否使用工厂重新贴标或原始标签

    # -----------------------------------------------------------------------------
    # PID controller
    # -----------------------------------------------------------------------------
    # We are minimizing the angle to the waypoint that is at least aim_distance
    # meters away, while driving
    self.aim_distance_fast = 3.0
    self.aim_distance_slow = 2.25
    # Meters per second threshold switching between aim_distance_fast and
    # aim_distance_slow
    self.aim_distance_threshold = 5.5
    # Controller
    self.turn_kp = 1.25
    self.turn_ki = 0.75
    self.turn_kd = 0.3
    self.turn_n = 20  # buffer size

    self.speed_kp = 5.0
    self.speed_ki = 0.5
    self.speed_kd = 1.0
    self.speed_n = 20  # buffer size

    self.max_throttle = 0.75  # upper limit on throttle signal value in dataset
    self.brake_speed = 0.4  # desired speed below which brake is triggered
    # ratio of speed to desired speed at which brake is triggered
    self.brake_ratio = 1.1
    self.clip_delta = 0.25  # maximum change in speed input to logitudinal controller
    self.clip_throttle = 0.75  # Maximum throttle allowed by the controller

    # Whether the model in and outputs will be visualized and saved into SAVE_PATH
    self.debug = False

    # -----------------------------------------------------------------------------
    # Object Detector
    # -----------------------------------------------------------------------------
    self.max_num_bbs = 30  # Maximum number of bounding boxes our system can detect.原始为30，由于我只使用双车道，因此这里改为15
    self.bb_confidence_threshold = 0.3  # Confidence of a bounding box that is needed for the detection to be accepted
    # CenterNet parameters
    self.num_dir_bins = 12
    self.fp16_enabled = False
    self.center_net_bias_init_with_prob = 0.1
    self.center_net_normal_init_std = 0.001
    self.top_k_center_keypoints = 100
    self.center_net_max_pooling_kernel = 3
    self.bb_input_channel = 64
    self.bb_feature_channel = 64
    self.num_bb_classes = 4

    # -----------------------------------------------------------------------------
    # TransFuser Model
    # -----------------------------------------------------------------------------
    # Waypoint GRU
    self.gru_hidden_size = 64
    self.gru_input_size = 256

    # Conv Encoder
    self.img_vert_anchors = self.camera_height // 32
    self.img_horz_anchors = self.camera_width // 32

    self.lidar_vert_anchors = self.lidar_resolution_height // 32
    self.lidar_horz_anchors = self.lidar_resolution_width // 32

    self.img_anchors = self.img_vert_anchors * self.img_horz_anchors
    self.lidar_anchors = self.lidar_vert_anchors * self.lidar_horz_anchors
    self.perspective_downsample_factor = 1  # Resolution at which the perspective auxiliary tasks are predicted
    self.bev_features_chanels = 64  # Number of channels for the BEV feature pyramid
    # 控制预测的bev语义分割图的像素
    self.bev_down_sample_factor = 4
    self.bev_upsample_factor = 2

    # GPT Encoder
    self.block_exp = 4
    self.n_layer = 2  # Number of transformer layers used in the vision backbone
    self.n_head = 4
    self.n_scale = 4
    self.embd_pdrop = 0.1
    self.resid_pdrop = 0.1
    self.attn_pdrop = 0.1
    self.gpt_linear_layer_init_mean = 0.0  # Mean of the normal distribution initialization for linear layers in the GPT
    self.gpt_linear_layer_init_std = 0.02  # Std of the normal distribution initialization for linear layers in the GPT
    self.gpt_layer_norm_init_weight = 1.0  # Initial weight of the layer norms in the gpt.

    self.predict_checkpoint_len = 10

    self.normalize_imagenet = True  # Whether to normalize the camera image by the imagenet distribution
    self.use_wp_gru = True  # 是否使用 WP 输出 GRU。

    # Semantic Segmentation
    self.use_semantic = True  # Whether to use semantic segmentation as auxiliary loss
    self.num_semantic_classes = 7
    self.classes = {
        0: [0, 0, 0],  # 未标记的
        1: [30, 170, 250],  # 车辆
        2: [200, 200, 200],  # 路
        3: [255, 255, 0],  # 灯
        4: [0, 255, 0],  # 行人
        5: [0, 255, 255],  # 车道线
        6: [255, 255, 255],  # 人行道
    }
    self.classes_list = [
        [0, 0, 0],  # 未标记的
        [250, 170, 30],  # 车辆
        [200, 200, 200],  # 路
        [0, 255, 255],  # 灯
        [0, 255, 0],  # 行人
        [255, 255, 0],  # 车道线
        [255, 255, 255],  # 人行道
    ]
    self.converter = [
        0,  # 未标记的
        0,  # 建筑
        0,  # 栅栏
        0,  # 其他
        4,  # 行人
        0,  # 电线杆
        5,  # 车道线
        2,  # 路
        6,  # 人行道
        0,  # 植物
        1,  # 车辆
        0,  # 墙
        0,  # 交通标志
        0,  # 天空
        0,  # 地面
        0,  # 桥
        0,  # 铁轨
        0,  # 护栏
        3,  # 交通灯
        0,  # 静止的
        0,  # 动态的
        0,  # 水
        0,  # 地形
    ]

    self.bev_converter = [
        0,  # unlabeled
        1,  # road
        2,  # sidewalk
        3,  # lane_markers
        4,  # lane_markers broken, you may cross them
        5,  # stop_signs
        6,  # traffic light green
        7,  # traffic light yellow
        8,  # traffic light red
        9,  # vehicle
        10,  # walker
    ]
    self.num_bev_semantic_classes = len(self.bev_converter)
    self.bev_classes_list = [  # Color format BGR
        [0, 0, 0],  # unlabeled
        [200, 200, 200],  # road
        [255, 255, 255],  # sidewalk
        [255, 255, 0],  # road line
        [50, 234, 157],  # road line broken
        [160, 160, 0],  # stop sign
        [0, 255, 0],  # light green
        [255, 255, 0],  # light yellow
        [255, 0, 0],  # light red
        [250, 170, 30],  # vehicle
        [0, 255, 0],  # pedestrian
    ]

    # 语义分割和深度图预测模型的参数
    self.deconv_channel_num_0 = 128  # Number of channels at the first deconvolution layer
    self.deconv_channel_num_1 = 64  # Number of channels at the second deconvolution layer
    self.deconv_channel_num_2 = 32  # Number of channels at the third deconvolution layer
    self.deconv_scale_factor_0 = 4  # Fraction of the down-sampling factor that will be up-sampled in the first Up-sample
    self.deconv_scale_factor_1 = 8  # Fraction of the down-sampling factor that will be up-sampled in the second Up-sample

    self.bev_grid_height_downsample_factor = 1.0  # Ratio by which the height size of the voxel grid in BEV decoder are larger than width and depth
    self.use_discrete_command = True  # 是否将离散命令作为网络的输入。
    self.add_features = True  # 主干网络末尾特征的融合方式：相加（true）或拼接（false）
    self.image_u_net_output_features = 512  # bev_encoder 中上采样编码图像的通道维度
    self.bev_latent_dim = 32  # C在 bev_encoder 中投影到 BEV 的图像的通道尺寸

    self.transformer_decoder_join = True
    self.num_transformer_decoder_layers = 6  # TransFormer 解码器的层数
    self.num_decoder_heads = 8

    self.wp_dilation = 1  # 路径点（wp）相对于标准 CARLA 20 FPS 仿真速率的时间膨胀因子

    self.extra_sensor_channels = 128  # 额外传感器嵌入的通道数

    self.use_tp = False  # 是否使用目标点作为TransFuser的输入（禁用以使GRU纯粹基于观测预测）
    # Unit meters. Points from the LiDAR higher than this threshold are discarded. Default uses all the points.
    self.max_height_lidar = 100.0

    self.tp_attention = False  # 在TF解码器添加一个TP，并利用注意力可视化机制来计算它
    self.multi_wp_output = False  # 对两个WP输出进行预测，并选取其中损失较小的那个

    # -----------------------------------------------------------------------------
    # Agent file
    # -----------------------------------------------------------------------------
    self.carla_frame_rate = 1.0 / 20.0  # CARLA 帧率（毫秒）
    # 用于对边界框进行非最大抑制的 Iou 阈值
    # 对集合的预测
    self.iou_treshold_nms = 0.2
    self.route_planner_min_distance = 7.5
    self.route_planner_max_distance = 50.0
    # 专家试图遵循的密集路线中航点的最小距离
    self.dense_route_planner_min_distance = 3.5
    self.dense_route_planner_max_distance = 50.0
    self.action_repeat = 1  # 我们重复网络动作的次数。
    # 爬行控制器开始触发之前的帧数。1100 大于红灯等待时间。
    self.stuck_threshold = 1100 / self.action_repeat
    self.creep_duration = 20 / self.action_repeat  # 我们将向前移动的帧数
    self.creep_throttle = 0.4
    # CARLA 需要一些时间来初始化，在此期间汽车的动作会被阻止。
    # 根据经验调整的数字
    self.inital_frames_delay = 2.0 / self.carla_frame_rate

    # Extent of the ego vehicles bounding box，可視化用
    self.ego_extent_x = 2.4508416652679443
    self.ego_extent_y = 1.0641621351242065
    self.ego_extent_z = 0.7553732395172119

    self.safety_box_z_min = 0.5
    self.safety_box_z_max = 1.5

    self.safety_box_y_min = -self.ego_extent_y * 0.8
    self.safety_box_y_max = self.ego_extent_y * 0.8

    self.safety_box_x_min = self.ego_extent_x
    self.safety_box_x_max = self.ego_extent_x + 2.5

    # 概率 0 - 1。如果对制动动作的信心高于该值，则选择制动作为动作。
    self.brake_uncertainty_threshold = 0.5
    self.checkpoint_buffer_len = 10  # 我们用于确保路线一致性的时间步长数

    self.ignore_index = -999  # Index to ignore for future bounding box prediction task.

    # -----------------------------------------------------------------------------
    # PlanT
    # -----------------------------------------------------------------------------
    self.use_plant = False
    self.plant_precision_pos = 7  # 7: 0.5 meters
    self.plant_precision_angle = 4  # 4: 1,875 km/h
    self.plant_precision_speed = 5  # 5: 22.5 degrees
    self.plant_precision_brake = 2  # 2: true, false
    self.plant_object_types = 6  # vehicle, pedestrian, traffic light, stop sign, route, other
    self.plant_num_attributes = 7  # x,y, extent x, extent y,yaw,speed, brake, (class)
    # Options: prajjwal1/bert-tiny, prajjwal1/bert-mini, prajjwal1/bert-small, prajjwal1/bert-medium
    self.plant_hf_checkpoint = 'prajjwal1/bert-medium'
    self.plant_embd_pdrop = 0.1
    self.plant_pretraining = None
    self.plant_pretraining_path = None
    self.plant_multitask = False
    self.plant_max_speed_pred = 60.0  # Maximum speed we classify when forcasting cars.
    self.forcast_time = 0.5  # Number of seconds we forcast into the future

  def initialize(self, root_dir='', setting='all', **kwargs):
    for k, v in kwargs.items():
      setattr(self, k, v)

    self.root_dir = root_dir
    train_dir = os.path.join(self.root_dir, 'train')  # 训练数据集路径
    test_dir = os.path.join(self.root_dir, 'test')  # 测试数据集路径

    # 训练及其测试设置
    if setting == 'all_train':
      ignore_town = 'this_key_does_not_exist'  # 不进行训练的城镇
      train_scenarios = ['s1', 's3', 's4', 's7', 's8', 's9']
      val_scenarios = ['s1', 's3', 's4', 's7']       # 进行测试的场景
    elif setting == 't1_train':
      ignore_town = 'Town02'
      train_scenarios = ['s1', 's3', 's4', 's7', 's8', 's9']
      val_scenarios = ['s1', 's3', 's4', 's7', 's8', 's9']
    elif setting == 'test':
      ignore_town = 'Town02'
      train_scenarios = ['s1']
      val_scenarios = ['s1']
    else:
      raise ValueError(f'Error: Selected setting: {setting} does not exist.')
    print('Setting: ', setting)

    # 场景文件夹
    self.train_scenario_folders = os.listdir(train_dir)
    self.test_scenario_folders = os.listdir(test_dir)

    self.train_data, self.val_data = [], []
    # 训练数据集
    for scenario in self.train_scenario_folders:
      if scenario[:2] not in train_scenarios:
        continue
      # 城镇文件夹
      town_folders = os.listdir(os.path.join(train_dir, scenario))
      for town in town_folders:
        # Only load as many repetitions as specified
        repetition = int(re.search('Repetition(\\d+)', town).group(1))  # 取出repetition数字
        if repetition >= self.num_repetitions:
          continue
        # We don't train on two towns and reserve them for validation
        if town.find(ignore_town) != -1:
          continue
        if not os.path.isfile(os.path.join(train_dir, town)):
          self.train_data.append(os.path.join(train_dir, scenario, town))
    # 训练测试集
    for scenario in self.test_scenario_folders:
      if scenario[:2] not in val_scenarios:
        continue
      town_folders = os.listdir(os.path.join(test_dir, scenario))
      for town in town_folders:
        if not os.path.isfile(os.path.join(test_dir, town)):
          self.val_data.append(os.path.join(test_dir, scenario, town))
