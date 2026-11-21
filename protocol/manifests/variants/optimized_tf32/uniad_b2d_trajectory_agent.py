import os
import json
import datetime
import pathlib
import time
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from collections import OrderedDict
# Import torch before carla: on some Linux setups Carla's native libs load first and
# break subsequent CUDA init in the same interpreter (torch.cuda.is_available() stays False).
import torch
import cv2
import carla
import numpy as np
from PIL import Image
from torchvision import transforms as T
from Bench2DriveZoo.team_code.pid_controller import PIDController
from Bench2DriveZoo.team_code.planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from mmcv import Config
from mmcv.models import build_model
from mmcv.utils import (get_dist_info, init_dist, load_checkpoint,wrap_fp16_model)
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as  mm_collate_to_batch_form
from mmcv.core.bbox import get_box_type
from pyquaternion import Quaternion
from scipy.optimize import fsolve
from srunner.scenariomanager.timer import GameTime
SAVE_PATH = os.environ.get('SAVE_PATH', None)
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)
CAMERA_IDS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
              'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')

def get_entry_point():
    return 'UniadAgent'

class UniadAgent(autonomous_agent.AutonomousAgent):
    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController() 
        self.config_path = path_to_conf_file.split('+')[0]
        self.ckpt_path = path_to_conf_file.split('+')[1]
        if IS_BENCH2DRIVE:
            self.save_name = path_to_conf_file.split('+')[-1]
        else:
            self.save_name = '_'.join(map(lambda x: '%02d' % x, (now.month, now.day, now.hour, now.minute, now.second)))
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        cfg = Config.fromfile(self.config_path)
        cfg.model['motion_head']['anchor_info_path'] = os.path.join('Bench2DriveZoo',cfg.model['motion_head']['anchor_info_path'])
        if hasattr(cfg, 'plugin'):
            if cfg.plugin:
                import importlib
                if hasattr(cfg, 'plugin_dir'):
                    plugin_dir = cfg.plugin_dir
                    plugin_dir = os.path.join("Bench2DriveZoo", plugin_dir)
                    _module_dir = os.path.dirname(plugin_dir)
                    _module_dir = _module_dir.split('/')
                    _module_path = _module_dir[0]
                    for m in _module_dir[1:]:
                        _module_path = _module_path + '.' + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)  
  
        self.model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        checkpoint = load_checkpoint(self.model, self.ckpt_path, map_location='cpu', strict=True)
        if not torch.cuda.is_available():
            cv = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
            raise RuntimeError(
                "torch.cuda.is_available() is False before model.cuda(). "
                f"CUDA_VISIBLE_DEVICES={cv!r}. "
                "Use a GPU machine, fix drivers, and check: "
                "CUDA_VISIBLE_DEVICES=0 python -c \"import torch; print(torch.cuda.is_available())\""
            )
        self.model.cuda()
        self.model.eval()
        self.device = 'cuda'
        self.uniad_precision = os.environ.get('UNIAD_PRECISION', 'fp32')
        if self.uniad_precision not in ('fp32', 'tf32', 'amp_fp16'):
            raise RuntimeError('UNIAD_PRECISION must be one of: fp32, tf32, amp_fp16')
        if self.uniad_precision == 'tf32':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        capture_flag = os.environ.get('CAPTURE_UNIAD_FEATURES', '0')
        if capture_flag not in ('0', '1'):
            raise RuntimeError('CAPTURE_UNIAD_FEATURES must be explicitly 0 or 1')
        self.capture_features = capture_flag == '1'
        self.schema_version = os.environ.get('SCHEMA_VERSION')
        self.evaluator_namespace = os.environ.get('EVALUATOR_NAMESPACE')
        self.generator_version = os.environ.get('GENERATOR_VERSION')
        if self.capture_features and not all((self.schema_version,
                                              self.evaluator_namespace,
                                              self.generator_version)):
            raise RuntimeError(
                'SCHEMA_VERSION, EVALUATOR_NAMESPACE, and GENERATOR_VERSION are '
                'required when CAPTURE_UNIAD_FEATURES=1'
            )
        self._feature_capture = {}
        self._feature_hook_handles = []
        self._camera_executor = ThreadPoolExecutor(max_workers=len(CAMERA_IDS))
        self._sensor_tap_root = None
        self._sensor_tap_mode = os.environ.get('SENSOR_TAP_MODE', 'disabled')
        if self._sensor_tap_mode not in ('disabled', 'required', 'synthetic-smoke'):
            raise RuntimeError('SENSOR_TAP_MODE must be disabled, required, or synthetic-smoke')
        self._sensor_tap_hz = float(os.environ.get('SENSOR_TAP_HZ', '10'))
        if not math.isfinite(self._sensor_tap_hz) or self._sensor_tap_hz <= 0 or self._sensor_tap_hz > 20:
            raise RuntimeError('SENSOR_TAP_HZ must be in (0, 20]')
        self._sensor_pending = []
        self._sensor_records = []
        self._sensor_last_frame = None
        self._sensor_last_time = None
        self._heavy_capture_hz = float(os.environ.get('ONSITE_HEAVY_CAPTURE_HZ', '10'))
        if (not math.isfinite(self._heavy_capture_hz) or self._heavy_capture_hz <= 0
                or self._heavy_capture_hz > self._sensor_tap_hz):
            raise RuntimeError('heavy capture frequency must be within the sensor tap frequency')
        self._heavy_capture_last_time = None
        self._heavy_capture_count = 0
        if self.capture_features:
            if not hasattr(self.model, 'motion_head') or self.model.motion_head is None:
                raise RuntimeError('feature capture requires model.motion_head')
            if not hasattr(self.model, 'planning_head') or self.model.planning_head is None:
                raise RuntimeError('feature capture requires model.planning_head')
            if not hasattr(self.model.planning_head, 'attn_module'):
                raise RuntimeError('feature capture requires planning_head.attn_module')
            self._feature_hook_handles = [
                self.model.motion_head.register_forward_hook(self._capture_motion_hook),
                self.model.planning_head.attn_module.register_forward_hook(self._capture_planning_hook),
            ]
        self.inference_only_pipeline = []
        for inference_only_pipeline in cfg.inference_only_pipeline:
            if inference_only_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph']:
                self.inference_only_pipeline.append(inference_only_pipeline)
        self.inference_only_pipeline = Compose(self.inference_only_pipeline)
        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.save_path = None
        self._im_transform = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
        self.last_steers = deque()
        self.lat_ref, self.lon_ref = 42.0, 2.0
        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0	
        self.prev_control = control
        if SAVE_PATH is not None:
            now = datetime.datetime.now()
            # string = pathlib.Path(os.environ['ROUTES']).stem + '_'
            string = self.save_name
            self.save_path = pathlib.Path(os.environ['SAVE_PATH']) / string
            self.save_path.mkdir(parents=True, exist_ok=False)
            (self.save_path / 'rgb_front').mkdir()
            (self.save_path / 'rgb_front_right').mkdir()
            (self.save_path / 'rgb_front_left').mkdir()
            (self.save_path / 'rgb_back').mkdir()
            (self.save_path / 'rgb_back_right').mkdir()
            (self.save_path / 'rgb_back_left').mkdir()
            (self.save_path / 'meta').mkdir()
            (self.save_path / 'bev').mkdir()
   
        # write extrinsics directly
        self.lidar2img = {
        'CAM_FRONT':np.array([[ 1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -9.52000000e+02],
                                  [ 0.00000000e+00,  4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                                  [ 0.00000000e+00,  1.00000000e+00,  0.00000000e+00, -1.19000000e+00],
                                 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
          'CAM_FRONT_LEFT':np.array([[ 6.03961325e-14,  1.39475744e+03,  0.00000000e+00, -9.20539908e+02],
                                   [-3.68618420e+02,  2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                   [-8.19152044e-01,  5.73576436e-01,  0.00000000e+00, -8.29094072e-01],
                                   [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
          'CAM_FRONT_RIGHT':np.array([[ 1.31064327e+03, -4.77035138e+02,  0.00000000e+00,-4.06010608e+02],
                                       [ 3.68618420e+02,  2.58109396e+02, -1.14251841e+03,-6.47296750e+02],
                                    [ 8.19152044e-01,  5.73576436e-01,  0.00000000e+00,-8.29094072e-01],
                                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00, 1.00000000e+00]]),
         'CAM_BACK':np.array([[-5.60166031e+02, -8.00000000e+02,  0.00000000e+00, -1.28800000e+03],
                     [ 5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                     [ 1.22464680e-16, -1.00000000e+00,  0.00000000e+00, -1.61000000e+00],
                     [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
        'CAM_BACK_LEFT':np.array([[-1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -6.84385123e+02],
                                  [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                  [-9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                                  [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
  
        'CAM_BACK_RIGHT': np.array([[ 3.60989788e+02, -1.34723223e+03,  0.00000000e+00, -1.04238127e+02],
                                    [ 4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                    [ 9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]])
        }
        self.lidar2cam = {
        'CAM_FRONT':np.array([[ 1.  ,  0.  ,  0.  ,  0.  ],
                                 [ 0.  ,  0.  , -1.  , -0.24],
                                 [ 0.  ,  1.  ,  0.  , -1.19],
                              [ 0.  ,  0.  ,  0.  ,  1.  ]]),
        'CAM_FRONT_LEFT':np.array([[ 0.57357644,  0.81915204,  0.  , -0.22517331],
                                      [ 0.        ,  0.        , -1.  , -0.24      ],
                                   [-0.81915204,  0.57357644,  0.  , -0.82909407],
                                   [ 0.        ,  0.        ,  0.  ,  1.        ]]),
          'CAM_FRONT_RIGHT':np.array([[ 0.57357644, -0.81915204, 0.  ,  0.22517331],
                                   [ 0.        ,  0.        , -1.  , -0.24      ],
                                   [ 0.81915204,  0.57357644,  0.  , -0.82909407],
                                   [ 0.        ,  0.        ,  0.  ,  1.        ]]),
        'CAM_BACK':np.array([[-1. ,  0.,  0.,  0.  ],
                             [ 0. ,  0., -1., -0.24],
                             [ 0. , -1.,  0., -1.61],
                             [ 0. ,  0.,  0.,  1.  ]]),
     
        'CAM_BACK_LEFT':np.array([[-0.34202014,  0.93969262,  0.  , -0.25388956],
                                  [ 0.        ,  0.        , -1.  , -0.24      ],
                                  [-0.93969262, -0.34202014,  0.  , -0.49288953],
                                  [ 0.        ,  0.        ,  0.  ,  1.        ]]),
  
        'CAM_BACK_RIGHT':np.array([[-0.34202014, -0.93969262,  0.  ,  0.25388956],
                                  [ 0.        ,  0.         , -1.  , -0.24      ],
                                  [ 0.93969262, -0.34202014 ,  0.  , -0.49288953],
                                  [ 0.        ,  0.         ,  0.  ,  1.        ]])
        }
        # These calibration tensors are immutable across ticks.  Materialize the
        # camera-ordered stacks once instead of allocating two np.stack results
        # for every control step.
        self._lidar2img_stacked = np.stack([self.lidar2img[cam] for cam in CAMERA_IDS], axis=0)
        self._lidar2cam_stacked = np.stack([self.lidar2cam[cam] for cam in CAMERA_IDS], axis=0)
        self._box_type_3d, _ = get_box_type('LiDAR')
        self.lidar2ego = np.array([[ 0. ,  1. ,  0. , -0.39],
                                   [-1. ,  0. ,  0. ,  0.  ],
                                   [ 0. ,  0. ,  1. ,  1.84],
                                   [ 0. ,  0. ,  0. ,  1.  ]])
        
        topdown_extrinsics =  np.array([[0.0, -0.0, -1.0, 50.0], [0.0, 1.0, -0.0, 0.0], [1.0, -0.0, 0.0, -0.0], [0.0, 0.0, 0.0, 1.0]])
        unreal2cam = np.array([[0,1,0,0], [0,0,-1,0], [1,0,0,0], [0,0,0,1]])
        self.coor2topdown = unreal2cam @ topdown_extrinsics
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    @staticmethod
    def _tensor_cpu(value, name):
        if not torch.is_tensor(value):
            raise RuntimeError('feature capture expected tensor: ' + name)
        if not torch.isfinite(value).all():
            raise RuntimeError('feature capture found non-finite tensor: ' + name)
        return value.detach().to(device='cpu', dtype=torch.float32)

    def _capture_motion_hook(self, module, inputs, output):
        if not self.capture_features:
            return
        if not isinstance(output, dict):
            raise RuntimeError('motion_head hook output must be a dict')
        required = ('all_traj_scores', 'all_traj_preds', 'traj_query')
        if any(key not in output for key in required):
            raise RuntimeError('motion_head hook output lacks required trajectory tensors')
        scores = output['all_traj_scores']
        preds = output['all_traj_preds']
        query = output['traj_query']
        if scores.ndim != 4 or preds.ndim != 6 or query.ndim != 5:
            raise RuntimeError(
                'unexpected motion feature shapes: scores={} preds={} query={}'.format(
                    tuple(scores.shape), tuple(preds.shape), tuple(query.shape)))
        if scores.shape[:3] != query.shape[:3] or scores.shape[3] != query.shape[3]:
            raise RuntimeError('motion score/query dimensions disagree')
        if preds.shape[:4] != scores.shape or preds.shape[-1] != 5:
            raise RuntimeError('motion prediction dimensions disagree with scores')
        if scores.shape[0] < 1 or scores.shape[1] != 1 or scores.shape[2] < 1:
            raise RuntimeError('motion feature batch/level/agent dimensions are invalid')
        final_scores = self._tensor_cpu(scores[-1, 0, -1], 'all_traj_scores[-1,0,-1]')
        final_preds = self._tensor_cpu(preds[-1, 0, -1], 'all_traj_preds[-1,0,-1]')
        final_query = self._tensor_cpu(query[-1, 0, -1], 'traj_query[-1,0,-1]')
        if final_scores.ndim != 1 or final_scores.shape[0] != 6:
            raise RuntimeError('expected six SDC motion modes, got {}'.format(tuple(final_scores.shape)))
        if final_preds.ndim != 3 or final_preds.shape[0] != 6 or final_preds.shape[2] != 5:
            raise RuntimeError('unexpected SDC trajectory parameter shape {}'.format(tuple(final_preds.shape)))
        if final_query.ndim != 2 or final_query.shape[0] != 6 or final_query.shape[1] != 256:
            raise RuntimeError('unexpected SDC trajectory query shape {}'.format(tuple(final_query.shape)))
        probabilities = torch.softmax(final_scores, dim=0)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
        top_values = torch.topk(probabilities, k=2).values
        endpoints = final_preds[:, -1, :2]
        self._feature_capture['motion'] = {
            'sdc_mode_logprob_6': final_scores.tolist(),
            'uncertainty_entropy': float(entropy),
            'top1_prob': float(top_values[0]),
            'uncertainty_margin': float(top_values[0] - top_values[1]),
            'mode_dispersion': float(endpoints.std(dim=0, unbiased=False).norm()),
            'motion_query_mean_256': final_query.mean(dim=0).tolist(),
            'motion_query_std_256': final_query.std(dim=0, unbiased=False).tolist(),
        }

    def _capture_planning_hook(self, module, inputs, output):
        if not self.capture_features:
            return
        value = self._tensor_cpu(output, 'planning_head.attn_module')
        if tuple(value.shape) != (1, 1, 256):
            raise RuntimeError('unexpected planning attention shape {}'.format(tuple(value.shape)))
        self._feature_capture['planning'] = {'planning_attn_256': value[0, 0].tolist()}

    def _build_feature_payload(self):
        if not self.capture_features:
            return None
        if set(self._feature_capture) != {'motion', 'planning'}:
            raise RuntimeError('UniAD feature hooks did not capture both heads: {}'.format(
                sorted(self._feature_capture)))
        motion = self._feature_capture['motion']
        return {
            'uncertainty': {
                'sdc_mode_logprob_6': motion['sdc_mode_logprob_6'],
                'uncertainty_entropy': motion['uncertainty_entropy'],
                'top1_prob': motion['top1_prob'],
                'uncertainty_margin': motion['uncertainty_margin'],
                'mode_dispersion': motion['mode_dispersion'],
            },
            'compact_feature': {
                'motion_query_mean_256': motion['motion_query_mean_256'],
                'motion_query_std_256': motion['motion_query_std_256'],
                'planning_attn_256': self._feature_capture['planning']['planning_attn_256'],
            },
        }

    def _init(self):
        
        try:
            locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
            lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
            EARTH_RADIUS_EQUA = 6378137.0
            def equations(vars):
                x, y = vars
                eq1 = lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * EARTH_RADIUS_EQUA) - math.cos(x * math.pi / 180) * y
                eq2 = math.log(math.tan((lat + 90) * math.pi / 360)) * EARTH_RADIUS_EQUA * math.cos(x * math.pi / 180) + locy - math.cos(x * math.pi / 180) * EARTH_RADIUS_EQUA * math.log(math.tan((90 + x) * math.pi / 360))
                return [eq1, eq2]
            initial_guess = [0, 0]
            solution = fsolve(equations, initial_guess)
            self.lat_ref, self.lon_ref = solution[0], solution[1]
        except Exception as e:
            print(e, flush=True)
            self.lat_ref, self.lon_ref = 0, 0        
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.metric_info = {}
        self.frame_timeline = []
        timeline_path = os.environ.get('TIMELINE_PATH')
        metric_info_path = os.environ.get('METRIC_INFO_PATH')
        if not timeline_path:
            raise RuntimeError('TIMELINE_PATH is required for timestamped frame capture')
        if not metric_info_path:
            raise RuntimeError('METRIC_INFO_PATH is required for UniAD feature capture')
        self.timeline_path = pathlib.Path(timeline_path)
        self.metric_info_path = pathlib.Path(metric_info_path)
        self.timeline_path.parent.mkdir(parents=True, exist_ok=True)
        self.metric_info_path.parent.mkdir(parents=True, exist_ok=True)
        if not all((self.schema_version, self.evaluator_namespace, self.generator_version)):
            raise RuntimeError(
                'SCHEMA_VERSION, EVALUATOR_NAMESPACE, and GENERATOR_VERSION are required'
            )
        self._metric_stream = self.metric_info_path.open('w', encoding='utf-8')
        self._init_sensor_tap()
        self._timeline_flush_interval = 50
        raw_flush_interval = os.environ.get('METRIC_FLUSH_INTERVAL', '20')
        try:
            self._metric_flush_interval = int(raw_flush_interval)
        except ValueError as exc:
            raise RuntimeError('METRIC_FLUSH_INTERVAL must be a positive integer') from exc
        if self._metric_flush_interval < 1:
            raise RuntimeError('METRIC_FLUSH_INTERVAL must be a positive integer')

    def _init_sensor_tap(self):
        if self._sensor_tap_mode == 'disabled':
            if os.environ.get('SENSOR_TAP_ROOT'):
                raise RuntimeError('SENSOR_TAP_ROOT set while SENSOR_TAP_MODE=disabled')
            return
        root_text = os.environ.get('SENSOR_TAP_ROOT')
        if not root_text:
            raise RuntimeError('SENSOR_TAP_ROOT is required for enabled sensor tap')
        self._sensor_tap_root = pathlib.Path(root_text)
        rgb_root = self._sensor_tap_root / 'rgb'
        for camera in CAMERA_IDS:
            (rgb_root / camera).mkdir(parents=True, exist_ok=True)
        specs = {item['id']: item for item in self.sensors() if item.get('type') == 'sensor.camera.rgb' and item.get('id') in CAMERA_IDS}
        if set(specs) != set(CAMERA_IDS):
            raise RuntimeError('sensor tap requires exactly six RGB camera specs')
        calibration = {'schema_version':'sensor_stream_v1','camera_ids':list(CAMERA_IDS),'cameras':specs,'lidar2cam':{k:np.asarray(self.lidar2cam[k]).tolist() for k in CAMERA_IDS},'lidar2img':{k:np.asarray(self.lidar2img[k]).tolist() for k in CAMERA_IDS}}
        payload=json.dumps(calibration, sort_keys=True, separators=(',',':')).encode('utf-8')
        calibration['calibration_sha256']=hashlib.sha256(payload).hexdigest()
        self._sensor_tap_root.mkdir(parents=True, exist_ok=True)
        (self._sensor_tap_root/'calibration_v1.json').write_text(json.dumps(calibration, indent=2),encoding='utf-8')
        self._sensor_stream=(self._sensor_tap_root/'frames_v1.jsonl').open('w',encoding='utf-8')
        self._sensor_executor=ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def _encode_sensor_jpeg(path, image):
        target=pathlib.Path(path); target.parent.mkdir(parents=True, exist_ok=True)
        temporary=target.with_name(target.name+'.tmp')
        Image.fromarray(np.asarray(image,dtype=np.uint8),mode='RGB').save(temporary,format='JPEG',quality=85,optimize=False)
        os.replace(str(temporary),str(target)); return str(target)

    def _capture_sensor_tap(self, tick_data, carla_elapsed_seconds):
        if self._sensor_tap_root is None: return
        frame_ids=tick_data['sensor_frame_ids']
        if len(set(frame_ids.values())) != 1: raise RuntimeError('six camera sensor frame ids are not aligned')
        frame_id=int(next(iter(frame_ids.values())))
        if self._sensor_last_frame is not None and frame_id <= self._sensor_last_frame: raise RuntimeError('sensor frame id is not strictly increasing')
        if self._sensor_last_time is not None and carla_elapsed_seconds <= self._sensor_last_time: raise RuntimeError('sensor timestamp is not strictly increasing')
        period=1.0/self._sensor_tap_hz
        if self._sensor_last_time is not None and carla_elapsed_seconds-self._sensor_last_time < period-1e-6: return
        self._sensor_last_frame=frame_id; self._sensor_last_time=float(carla_elapsed_seconds)
        files={}
        for camera in CAMERA_IDS:
            path=self._sensor_tap_root/'rgb'/camera/('%08d.jpg'%frame_id)
            self._sensor_pending.append(self._sensor_executor.submit(self._encode_sensor_jpeg,path,tick_data['raw_imgs'][camera]))
            files[camera]={'path':str(path.relative_to(self._sensor_tap_root)),'frame_id':frame_id}
        if len(self._sensor_pending)>=2:
            for future in self._sensor_pending: future.result()
            self._sensor_pending=[]
        heavy_due = (self._heavy_capture_last_time is None or
                     carla_elapsed_seconds - self._heavy_capture_last_time >=
                     1.0 / self._heavy_capture_hz - 1e-6)
        heavy_index = None
        if heavy_due:
            heavy_index = self._heavy_capture_count
            self._heavy_capture_count += 1
            self._heavy_capture_last_time = float(carla_elapsed_seconds)
        record={'agent_step':int(self.step),'carla_frame_id':frame_id,'carla_elapsed_seconds':float(carla_elapsed_seconds),'timestamp_source':'carla_elapsed_seconds','cameras':files,'heavy_capture_index':heavy_index}
        self._sensor_records.append(record)
        self._sensor_stream.write(json.dumps(record, sort_keys=True) + '\n')
        if len(self._sensor_records) % 10 == 0:
            self._sensor_stream.flush()

    def sensors(self):
        sensors =[
                # camera rgb
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.80, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'width': 1600, 'height': 900, 'fov': 70,
                    'id': 'CAM_FRONT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0,
                    'width': 1600, 'height': 900, 'fov': 70,
                    'id': 'CAM_FRONT_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0,
                    'width': 1600, 'height': 900, 'fov': 70,
                    'id': 'CAM_FRONT_RIGHT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -2.0, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0,
                    'width': 1600, 'height': 900, 'fov': 110,
                    'id': 'CAM_BACK'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0,
                    'width': 1600, 'height': 900, 'fov': 70,
                    'id': 'CAM_BACK_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0,
                    'width': 1600, 'height': 900, 'fov': 70,
                    'id': 'CAM_BACK_RIGHT'
                },
                # imu
                {
                    'type': 'sensor.other.imu',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.05,
                    'id': 'IMU'
                },
                # gps
                {
                    'type': 'sensor.other.gnss',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.01,
                    'id': 'GPS'
                },
                # speed
                {
                    'type': 'sensor.speedometer',
                    'reading_frequency': 20,
                    'id': 'SPEED'
                },
                
            ]
        
        if IS_BENCH2DRIVE:
            sensors += [
                    {	
                        'type': 'sensor.camera.rgb',
                        'x': 0.0, 'y': 0.0, 'z': 50.0,
                        'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                        'width': 512, 'height': 512, 'fov': 5 * 10.0,
                        'id': 'bev'
                    }]
        return sensors

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 20]
        def convert_camera(cam):
            image = cv2.cvtColor(input_data[cam][1][:, :, :3], cv2.COLOR_BGR2RGB)
            encoded_ok, encoded = cv2.imencode('.jpg', image, encode_param)
            if not encoded_ok:
                raise RuntimeError('JPEG encoding failed for ' + cam)
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is None:
                raise RuntimeError('JPEG decoding failed for ' + cam)
            return cam, decoded

        futures = [self._camera_executor.submit(convert_camera, cam) for cam in CAMERA_IDS]
        imgs = {}
        for future in futures:
            cam, image = future.result()
            imgs[cam] = image
        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
        pos = self.gps_to_location(gps)
        near_node, near_command = self._route_planner.run_step(pos)
        if (math.isnan(compass) == True): #It can happen that the compass sends nan for a few frames
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        raw_imgs = {cam: input_data[cam][1][:, :, :3][:, :, ::-1].copy() for cam in CAMERA_IDS}
        sensor_frame_ids = {cam: int(input_data[cam][0]) for cam in CAMERA_IDS}
        result = {
                'imgs': imgs,
                'raw_imgs': raw_imgs,
                'sensor_frame_ids': sensor_frame_ids,
                'gps': gps,
                'pos':pos,
                'speed': speed,
                'compass': compass,
                'bev': bev,
                'acceleration':acceleration,
                'angular_velocity':angular_velocity,
                'command_near':near_command,
                'command_near_xy':near_node
    
                }
        
        return result
    
    @torch.inference_mode()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        results = {}
        results['img'] = []
        results['folder'] = ' '
        results['scene_token'] = ' '  
        results['frame_idx'] = 0
        try:
            carla_elapsed_seconds = float(timestamp)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('CARLA elapsed timestamp is required; refusing step/20 fallback') from exc
        if not np.isfinite(carla_elapsed_seconds):
            raise RuntimeError('CARLA elapsed timestamp must be finite; refusing fallback')
        results['timestamp'] = carla_elapsed_seconds
        self._capture_sensor_tap(tick_data, carla_elapsed_seconds)
        results['box_type_3d'] = self._box_type_3d
  
        for cam in CAMERA_IDS:
            results['img'].append(tick_data['imgs'][cam])
        results['lidar2img'] = self._lidar2img_stacked
        results['lidar2cam'] = self._lidar2cam_stacked
  
        raw_theta = tick_data['compass']   if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi/2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
  
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180 
        results['can_bus'] = can_bus
        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        results['command'] = command
  
        theta_to_lidar = raw_theta
        command_near_xy = np.array([tick_data['command_near_xy'][0]-can_bus[0],-tick_data['command_near_xy'][1]-can_bus[1]])
        rotation_matrix = np.array([[np.cos(theta_to_lidar),-np.sin(theta_to_lidar)],[np.sin(theta_to_lidar),np.cos(theta_to_lidar)]])
        local_command_xy = rotation_matrix @ command_near_xy
  
        ego2world = np.eye(4)
        ego2world[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2,3] = can_bus[0:2]
        lidar2global = ego2world @ self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3,0:3]
        results['l2g_t'] = lidar2global[0:3,3]
        stacked_imgs = np.stack(results['img'],axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape
        results = self.inference_only_pipeline(results)
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data[0]):
                    data[0] = data[0].to(self.device)
        self._feature_capture = {}
        if self.uniad_precision == 'amp_fp16':
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                output_data_batch = self.model(input_data_batch, return_loss=False, rescale=True)
        else:
            output_data_batch = self.model(input_data_batch, return_loss=False, rescale=True)
        out_truck =  output_data_batch[0]['planning']['result_planning']['sdc_traj'][0].cpu().numpy()
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out_truck, tick_data['speed'], local_command_xy)
        if brake_traj < 0.05: brake_traj = 0.0
        if throttle_traj > brake_traj: brake_traj = 0.0
        if tick_data['speed']>5:
            throttle_traj = 0
        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'only_traj'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        self.pid_metadata['plan'] = out_truck.tolist()
        metric_info = self.get_metric_info()
        metric_info['agent_step'] = self.step
        metric_info['carla_elapsed_seconds'] = carla_elapsed_seconds
        metric_info['timestamp_source'] = 'carla_elapsed_seconds'
        metric_info['uniad_precision'] = self.uniad_precision
        features = self._build_feature_payload()
        self.metric_info[self.step] = metric_info
        timeline_record = {
            'agent_step': int(self.step),
            'carla_elapsed_seconds': carla_elapsed_seconds,
            'timestamp_source': metric_info['timestamp_source'],
        }
        self.frame_timeline.append(timeline_record)
        frame_record = {
            'agent_step': int(self.step),
            'carla_elapsed_seconds': float(carla_elapsed_seconds),
            'timestamp_source': 'carla_elapsed_seconds',
            'schema_version': self.schema_version,
            'evaluator_namespace': self.evaluator_namespace,
            'generator_version': self.generator_version,
            'state': metric_info,
            'control': {
                'steer': float(control.steer),
                'throttle': float(control.throttle),
                'brake': float(control.brake),
            },
            'plan': out_truck.tolist(),
            'carla_world_frame': int(GameTime.get_frame()),
            'sensor_frame_ids': {name: int(value) for name, value in tick_data['sensor_frame_ids'].items()},
            'model_forward': True,
            'student_prediction_source_step': int(self.step),
            'heavy_capture_index': (
                self._sensor_records[-1]['heavy_capture_index']
                if self._sensor_records and self._sensor_records[-1]['agent_step'] == self.step
                else None
            ),
        }
        if any(value != frame_record['carla_world_frame'] for value in frame_record['sensor_frame_ids'].values()):
            raise RuntimeError('UniAD camera sensor frames differ from CARLA world frame')
        if features is not None:
            frame_record['features'] = features
        self._metric_stream.write(json.dumps(frame_record, ensure_ascii=False, allow_nan=False) + '\n')
        if self.step % self._metric_flush_interval == 0:
            self._metric_stream.flush()
        if self.step % self._timeline_flush_interval == 0:
            self._write_timeline_snapshot()
        if SAVE_PATH is not None and os.environ.get('SAVE_IMAGES', '0') == '1' and self.step % 1 == 0:
            self.save(tick_data)
        self.prev_control = control
        return control

    def _write_timeline_snapshot(self):
        temporary = self.timeline_path.with_name(self.timeline_path.name + '.tmp')
        temporary.write_text(json.dumps(self.frame_timeline, indent=2), encoding='utf-8')
        os.replace(str(temporary), str(self.timeline_path))

    def save(self, tick_data):
        frame = self.step // 10
        Image.fromarray(tick_data['imgs']['CAM_FRONT']).save(self.save_path / 'rgb_front' / ('%04d.png' % frame))
        Image.fromarray(tick_data['imgs']['CAM_FRONT_LEFT']).save(self.save_path / 'rgb_front_left' / ('%04d.png' % frame))
        Image.fromarray(tick_data['imgs']['CAM_FRONT_RIGHT']).save(self.save_path / 'rgb_front_right' / ('%04d.png' % frame))
        Image.fromarray(tick_data['imgs']['CAM_BACK']).save(self.save_path / 'rgb_back' / ('%04d.png' % frame))
        Image.fromarray(tick_data['imgs']['CAM_BACK_LEFT']).save(self.save_path / 'rgb_back_left' / ('%04d.png' % frame))
        Image.fromarray(tick_data['imgs']['CAM_BACK_RIGHT']).save(self.save_path / 'rgb_back_right' / ('%04d.png' % frame))
        Image.fromarray(tick_data['bev']).save(self.save_path / 'bev' / ('%04d.png' % frame))
        outfile = open(self.save_path / 'meta' / ('%04d.json' % frame), 'w')
        json.dump(self.pid_metadata, outfile, indent=4)
        outfile.close()

        # metric info
        outfile = open(self.save_path / 'metric_info.json', 'w')
        json.dump(self.metric_info, outfile, indent=4)
        outfile.close()
        with open(self.save_path / 'frame_timeline_v1.json', 'w') as outfile:
            json.dump(self.frame_timeline, outfile, indent=2)

    def destroy(self):
        errors = []
        try:
            if getattr(self, '_sensor_tap_root', None) is not None:
                for future in getattr(self, '_sensor_pending', []): future.result()
                self._sensor_pending=[]
                if getattr(self, '_sensor_stream', None) is not None:
                    self._sensor_stream.flush(); self._sensor_stream.close()
                if getattr(self, '_sensor_executor', None) is not None:
                    self._sensor_executor.shutdown(wait=True)
                self._sensor_stream=None
            if hasattr(self, '_metric_stream') and self._metric_stream is not None:
                self._metric_stream.flush(); self._metric_stream.close(); self._metric_stream = None
            if hasattr(self, 'timeline_path'): self._write_timeline_snapshot()
        except Exception as exc:
            errors.append('artifact_flush_failed: {}'.format(exc))
        try:
            for handle in getattr(self, '_feature_hook_handles', []):
                handle.remove()
            self._feature_hook_handles = []
        except Exception as exc:
            errors.append('feature_hook_cleanup_failed: {}'.format(exc))
        try:
            executor = getattr(self, '_camera_executor', None)
            if executor is not None:
                executor.shutdown(wait=True)
                self._camera_executor = None
        except Exception as exc:
            errors.append('camera_executor_cleanup_failed: {}'.format(exc))
        del self.model
        torch.cuda.empty_cache()
        if errors:
            raise RuntimeError('; '.join(errors))

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        # gps content: numpy array: [lat, lon, alt]
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat+90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])
