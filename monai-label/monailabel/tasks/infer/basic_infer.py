# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import hashlib
import logging
import os
import time
from datetime import datetime
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from glob import glob as glob
import SimpleITK as sitk
import numpy as np
import nibabel as nib

import torch
from monai.data import decollate_batch
from monai.inferers import Inferer, SimpleInferer, SlidingWindowInferer
from monai.utils import deprecated

import pathlib
from pydicom.filereader import dcmread
import traceback

from monailabel.interfaces.exception import MONAILabelError, MONAILabelException
from monailabel.interfaces.tasks.infer_v2 import InferTask, InferType
from monailabel.interfaces.utils.transform import dump_data, run_transforms
from monailabel.transform.cache import CacheTransformDatad
from monailabel.transform.writer import ClassificationWriter, DetectionWriter, Writer
from monailabel.utils.others.generic import device_list, device_map, name_to_device
from monailabel.utils.others.helper import (
    get_scanline_filled_points_3d,
    clean_and_densify_polyline,
    spherical_kernel,
    calculate_dice,
    timeout_context,
)
from monailabel.utils.others.medgemma import window_mri, window, _encode
from sam2.build_sam import build_sam2_video_predictor, build_sam2_video_predictor_npz
from sam3.model_builder import build_sam3_video_model

import requests
from PIL import Image
from huggingface_hub import snapshot_download

sam2_checkpoint = "/code/checkpoints/sam2.1_hiera_tiny.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
medsam2_checkpoint = "/code/checkpoints/MedSAM2_latest.pt"
medsam2_model_cfg = "configs/sam2.1/sam2.1_hiera_t512.yaml"
sam3_checkpoint = "/code/checkpoints/sam3.pt"

REPO_ID = "nnInteractive/nnInteractive"
MODEL_NAME = "nnInteractive_v1.0"
DOWNLOAD_DIR = "/code/checkpoints"

download_path = snapshot_download(
    repo_id=REPO_ID,
    allow_patterns=[f"{MODEL_NAME}/*"],
    local_dir=DOWNLOAD_DIR,
)

# Disabled heavy components for stable startup
VOX_MODEL_NAME = "voxtell_v1.1"
vox_download_path = None
vox_model_path = None
vox_predictor = None

gem_processor = None
gem_model = None

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

session = nnInteractiveInferenceSession(
    device=torch.device("cuda:0"),
    use_torch_compile=False,
    verbose=False,
    torch_n_threads=os.cpu_count(),
    do_autozoom=True,
    use_pinned_memory=True,
)

model_path = os.path.join(DOWNLOAD_DIR, MODEL_NAME)
session.initialize_from_trained_model_folder(model_path)

predictor_sam2 = build_sam2_video_predictor(model_cfg, sam2_checkpoint, vos_optimized=False)

if os.path.exists(sam3_checkpoint):
    sam3_model = build_sam3_video_model(checkpoint_path=sam3_checkpoint)
    predictor_sam3 = sam3_model.tracker
    predictor_sam3.backbone = sam3_model.detector.backbone
else:
    print(f"Warning: SAM3 checkpoint not found at {sam3_checkpoint}, skipping SAM3 model initialization")
    sam3_model = None
    predictor_sam3 = None

predictor_med = build_sam2_video_predictor_npz(medsam2_model_cfg, medsam2_checkpoint, vos_optimized=False)

logger = logging.getLogger(__name__)


class CallBackTypes(str, Enum):
    PRE_TRANSFORMS = "PRE_TRANSFORMS"
    INFERER = "INFERER"
    INVERT_TRANSFORMS = "INVERT_TRANSFORMS"
    POST_TRANSFORMS = "POST_TRANSFORMS"
    WRITER = "WRITER"


class BasicInferTask(InferTask):
    """
    Basic Inference Task Helper
    """

    def __init__(
        self,
        path: Union[None, str, Sequence[str]],
        network: Union[None, Any],
        type: Union[str, InferType],
        labels: Union[str, None, Sequence[str], Dict[Any, Any]],
        dimension: int,
        description: str,
        model_state_dict: str = "model",
        input_key: str = "image",
        output_label_key: str = "pred",
        output_json_key: str = "result",
        config: Union[None, Dict[str, Any]] = None,
        load_strict: bool = True,
        roi_size=None,
        preload=False,
        train_mode=False,
        skip_writer=False,
    ):
        super().__init__(type, labels, dimension, description, config)

        self.path = [] if not path else [path] if isinstance(path, str) else path
        self.network = network
        self.model_state_dict = model_state_dict
        self.input_key = input_key
        self.output_label_key = output_label_key
        self.output_json_key = output_json_key
        self.load_strict = load_strict
        self.roi_size = roi_size
        self.train_mode = train_mode
        self.skip_writer = skip_writer

        self._session_image: Dict[str, Any] = {"seriesInstanceUID": None}
        self._session_used_interactions = {
            "pos_points": set(),
            "neg_points": set(),
            "pos_boxes": set(),
            "neg_boxes": set(),
            "pos_lassos": set(),
            "neg_lassos": set(),
            "pos_scribbles": set(),
            "neg_scribbles": set(),
        }
        self._networks: Dict = {}

        self._config.update({"device": device_list()})

        if config:
            self._config.update(config)

        if preload:
            for device in device_map().values():
                logger.info(f"Preload Network for device: {device}")
                self._get_network(device, None)

    def info(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "labels": self.labels,
            "dimension": self.dimension,
            "description": self.description,
            "config": self.config(),
        }

    def config(self) -> Dict[str, Any]:
        return self._config

    def is_valid(self) -> bool:
        if self.network or self.type == InferType.SCRIBBLES:
            return True

        for path in reversed(self.path):
            if path and os.path.exists(path):
                return True
        return False

    def get_path(self, validate=True):
        if not self.path:
            return None
        for path in reversed(self.path):
            if path and (not validate or os.path.exists(path)):
                return path
        return None

    @deprecated(since="0.8.0", msg_suffix="This feature is not supported anymore")
    def add_cache_transform(self, t, data, keys=("image", "image_meta_dict"), hash_key=("image_path", "model")):
        pass

    @abstractmethod
    def pre_transforms(self, data=None) -> Sequence[Callable]:
        pass

    def inverse_transforms(self, data=None) -> Union[None, Sequence[Callable]]:
        return None

    @abstractmethod
    def post_transforms(self, data=None) -> Sequence[Callable]:
        pass

    def inferer(self, data=None) -> Inferer:
        input_shape = data[self.input_key].shape if data else None
        roi_size = data.get("roi_size", self.roi_size) if data else self.roi_size
        sw_batch_size = data.get("sw_batch_size", 1) if data else 1
        sw_overlap = data.get("sw_overlap", 0.25) if data else 0.25
        device = data.get("device")

        sliding = False
        if input_shape and roi_size:
            for i in range(len(roi_size)):
                if input_shape[-i] > roi_size[-i]:
                    sliding = True

        if sliding:
            return SlidingWindowInferer(
                roi_size=roi_size,
                overlap=sw_overlap,
                sw_batch_size=sw_batch_size,
                sw_device=device,
                device=device,
            )
        return SimpleInferer()

    def detector(self, data=None) -> Optional[Callable]:
        return None

    def add_prompt(self, prompt, prompt_type):
        prompt_hash = hashlib.md5(np.array(prompt).tobytes()).hexdigest()
        self._session_used_interactions[prompt_type].add(prompt_hash)

    def is_prompt_used(self, prompt, prompt_type):
        prompt_hash = hashlib.md5(np.array(prompt).tobytes()).hexdigest()
        return prompt_hash in self._session_used_interactions[prompt_type]

    def __call__(self, request, callbacks: Union[Dict[CallBackTypes, Any], None] = None) -> Union[Dict, Tuple[str, Dict[str, Any]]]:
        begin = time.time()
        req = copy.deepcopy(self._config)
        req.update(request)

        device = name_to_device(req.get("device", "cuda"))
        req["device"] = device

        logger.setLevel(req.get("logging", "INFO").upper())
        if req.get("image") is not None and isinstance(req.get("image"), str):
            logger.info(f"Infer Request (final): {req}")
            data = copy.deepcopy(req)
            data.update({"image_path": req.get("image")})
        else:
            dump_data(req, logger.level)
            data = req

        callbacks = callbacks if callbacks else {}
        callback_run_pre_transforms = callbacks.get(CallBackTypes.PRE_TRANSFORMS)
        callback_run_inferer = callbacks.get(CallBackTypes.INFERER)
        callback_run_invert_transforms = callbacks.get(CallBackTypes.INVERT_TRANSFORMS)
        callback_run_post_transforms = callbacks.get(CallBackTypes.POST_TRANSFORMS)
        callback_writer = callbacks.get(CallBackTypes.WRITER)

        final_result_json = {}
        result_json = {}
        nnInter = data["nninter"]

        if nnInter == "reset":
            for _, lst in self._session_used_interactions.items():
                lst.clear()
            session.reset_interactions()
            logger.info("Reset nninter")
            return "/code/predictions/reset.nii.gz", final_result_json

        dicom_dir = data["image"].split(".nii.gz")[0]
        seriesInstanceUID = dicom_dir.split("/")[-1]
        logger.info(f"Series Instance UID: {seriesInstanceUID}")

        reader = sitk.ImageSeriesReader()
        dicom_filenames = reader.GetGDCMSeriesFileNames(dicom_dir)
        dcm_img_sample = dcmread(dicom_filenames[0], stop_before_pixels=True)
        dcm_img_sample_2 = dcmread(dicom_filenames[1], stop_before_pixels=True)

        instanceNumber = dcm_img_sample[0x00200013].value if 0x00200013 in dcm_img_sample.keys() else None
        instanceNumber2 = dcm_img_sample_2[0x00200013].value if 0x00200013 in dcm_img_sample_2.keys() else None
        logger.info(f"Prompt First InstanceNumber: {instanceNumber}")
        logger.info(f"Prompt Second InstanceNumber: {instanceNumber2}")

        contrast_center = dcm_img_sample[0x00281050].value if 0x00281050 in dcm_img_sample.keys() else None
        contrast_window = dcm_img_sample[0x00281051].value if 0x00281051 in dcm_img_sample.keys() else None

        modality_type = "Other"
        if 0x00080060 in dcm_img_sample.keys():
            modality = dcm_img_sample[0x00080060].value
            if modality in ["CT", "SC"]:
                modality_type = "CT"
            elif modality == "MR":
                modality_type = "MR"
            logger.info(f"Modality: {modality_type}")

        if contrast_window is not None and contrast_center is not None:
            if contrast_window.__class__.__name__ == "MultiValue":
                contrast_window = contrast_window[0]
            if contrast_center.__class__.__name__ == "MultiValue":
                contrast_center = contrast_center[0]

        image_series_desc = dcm_img_sample[0x0008103e].value if 0x0008103e in dcm_img_sample.keys() else ""

        reader.SetFileNames(dicom_filenames)
        img = reader.Execute()

        logger.info(f"Before nnInter: {time.time() - begin} secs")

        if nnInter:
            start = time.time()
            img_np = sitk.GetArrayFromImage(img)[None]

            if img_np.ndim != 4:
                raise ValueError("Input image must be 4D with shape (1, x, y, z)")

            if nnInter == "init":
                if seriesInstanceUID is not None and self._session_image["seriesInstanceUID"] != seriesInstanceUID:
                    self._session_image["seriesInstanceUID"] = seriesInstanceUID
                    try:
                        logger.info("Only first time, no image at nnInter or image changed")
                        session.set_image(img_np)
                        session.set_target_buffer(torch.zeros(img_np.shape[1:], dtype=torch.uint8))
                    except Exception as init_error:
                        logger.error(f"Failed to initialize session: {init_error}")
                for _, lst in self._session_used_interactions.items():
                    lst.clear()
                session.reset_interactions()
                return "/code/predictions/init.nii.gz", final_result_json

            logger.info(f"interactions in _session_used_interactions: {self._session_used_interactions}")

            if nnInter == "medGemma":
                logger.warning("MedGemma is disabled in this build")
                raise RuntimeError("MedGemma is disabled in this build")

            if len(data["texts"]) == 1 and data["texts"][0] != "" and data["texts"][0] != {}:
                logger.warning("VoxTell is disabled in this build")
                return "/code/predictions/voxtell_disabled.nii.gz", {"error": "VoxTell disabled"}

            def _safe_interaction(perform_callable):
                try:
                    if session.original_image_shape is None or session.preprocessed_image is None:
                        logger.info(f"Check queue size: {session.executor._work_queue.qsize()}")
                        logger.info("Set image and target buffer before interaction")
                        if seriesInstanceUID is not None and self._session_image["seriesInstanceUID"] != seriesInstanceUID:
                            logger.info("Series Instance UID changed -> update")
                            self._session_image["seriesInstanceUID"] = seriesInstanceUID
                        if session.executor._work_queue.qsize() == 0 and session.preprocess_future is None:
                            session.set_image(img_np)
                            session.set_target_buffer(torch.zeros(img_np.shape[1:], dtype=torch.uint8))

                        max_wait_time = 5.0
                        wait_interval = 0.1
                        waited_time = 0.0
                        while session.preprocessed_image is None and waited_time < max_wait_time:
                            time.sleep(wait_interval)
                            waited_time += wait_interval

                        if session.preprocessed_image is None:
                            logger.warning(f"Session preprocessed_image still None after {max_wait_time}s wait")
                            logger.info(f"Check queue size: {session.executor._work_queue.qsize()}")
                            logger.warning("Shutdown executor and assign again")
                            session.executor.shutdown(wait=False, cancel_futures=True)
                            session.executor = ThreadPoolExecutor(max_workers=2)
                            session._reset_session()
                            logger.info(f"Check queue size: {session.executor._work_queue.qsize()}")
                            return False
                        else:
                            logger.info(f"Session preprocessed_image ready after {waited_time:.2f}s")

                    logger.info(f"Check queue size: {session.executor._work_queue.qsize()}")
                    with timeout_context(seconds=5):
                        perform_callable()
                    return True
                except Exception as e:
                    logger.error(f"Error during interaction: {e}")
                    logger.error(f"Full traceback: {traceback.format_exc()}")
                    try:
                        logger.info(f"Check queue size: {session.executor._work_queue.qsize()}")
                        logger.warning("Shutdown executor and assign again")
                        session.executor.shutdown(wait=False, cancel_futures=True)
                        session.executor = ThreadPoolExecutor(max_workers=2)
                        session._reset_session()
                    except Exception as reset_error:
                        logger.error(f"Failed to reset session: {reset_error}")
                    return False

            if len(data["pos_points"]) != 0:
                result_json["pos_points"] = copy.deepcopy(data["pos_points"])
                for point in data["pos_points"]:
                    if not self.is_prompt_used(point, "pos_points"):
                        self.add_prompt(point, "pos_points")
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            point[2] = img_np.shape[1] - 1 - point[2]
                        if not _safe_interaction(lambda: session.add_point_interaction(tuple(point[::-1]), include_interaction=True)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add pos points")

            if len(data["neg_points"]) != 0:
                result_json["neg_points"] = copy.deepcopy(data["neg_points"])
                for point in data["neg_points"]:
                    if not self.is_prompt_used(point, "neg_points"):
                        self.add_prompt(point, "neg_points")
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            point[2] = img_np.shape[1] - 1 - point[2]
                        if not _safe_interaction(lambda: session.add_point_interaction(tuple(point[::-1]), include_interaction=False)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add neg points")

            if len(data["pos_boxes"]) != 0:
                result_json["pos_boxes"] = copy.deepcopy(data["pos_boxes"])
                for box in data["pos_boxes"]:
                    if not self.is_prompt_used(box, "pos_boxes"):
                        self.add_prompt(box, "pos_boxes")
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            box[0][2] = img_np.shape[1] - 1 - box[0][2]
                            box[1][2] = img_np.shape[1] - 1 - box[1][2]
                        box[0] = box[0][::-1]
                        box[1] = box[1][::-1]
                        if not _safe_interaction(lambda: session.add_bbox_interaction(
                            [[box[0][0], box[1][0] + 1], [box[0][1], box[1][1]], [box[0][2], box[1][2]]],
                            include_interaction=True,
                        )):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add a box")

            if len(data["neg_boxes"]) != 0:
                result_json["neg_boxes"] = copy.deepcopy(data["neg_boxes"])
                for box in data["neg_boxes"]:
                    if not self.is_prompt_used(box, "neg_boxes"):
                        self.add_prompt(box, "neg_boxes")
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            box[0][2] = img_np.shape[1] - 1 - box[0][2]
                            box[1][2] = img_np.shape[1] - 1 - box[1][2]
                        box[0] = box[0][::-1]
                        box[1] = box[1][::-1]
                        if not _safe_interaction(lambda: session.add_bbox_interaction(
                            [[box[0][0], box[1][0] + 1], [box[0][1], box[1][1]], [box[0][2], box[1][2]]],
                            include_interaction=False,
                        )):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add a box")

            if len(data["pos_lassos"]) != 0:
                result_json["pos_lassos"] = copy.deepcopy(data["pos_lassos"])
                for lasso in data["pos_lassos"]:
                    if not self.is_prompt_used(lasso, "pos_lassos"):
                        self.add_prompt(lasso, "pos_lassos")
                        lasso = get_scanline_filled_points_3d(clean_and_densify_polyline(lasso))
                        lassoMask = np.zeros(img_np.shape[1:], dtype=np.uint8)
                        filled_indices = np.asarray(lasso)
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            filled_indices[:, 2] = img_np.shape[1] - 1 - filled_indices[:, 2]
                        x, y, z = filled_indices[:, 0], filled_indices[:, 1], filled_indices[:, 2]
                        valid = (
                            (x >= 0) & (x < img_np.shape[3]) &
                            (y >= 0) & (y < img_np.shape[2]) &
                            (z >= 0) & (z < img_np.shape[1])
                        )
                        lassoMask[z[valid], y[valid], x[valid]] = 1
                        if not _safe_interaction(lambda: session.add_lasso_interaction(lassoMask, include_interaction=True)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add a lasso")

            if len(data["neg_lassos"]) != 0:
                result_json["neg_lassos"] = copy.deepcopy(data["neg_lassos"])
                for lasso in data["neg_lassos"]:
                    if not self.is_prompt_used(lasso, "neg_lassos"):
                        self.add_prompt(lasso, "neg_lassos")
                        lasso = get_scanline_filled_points_3d(clean_and_densify_polyline(lasso))
                        lassoMask = np.zeros(img_np.shape[1:], dtype=np.uint8)
                        filled_indices = np.asarray(lasso)
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            filled_indices[:, 2] = img_np.shape[1] - 1 - filled_indices[:, 2]
                        x, y, z = filled_indices[:, 0], filled_indices[:, 1], filled_indices[:, 2]
                        valid = (
                            (x >= 0) & (x < img_np.shape[3]) &
                            (y >= 0) & (y < img_np.shape[2]) &
                            (z >= 0) & (z < img_np.shape[1])
                        )
                        lassoMask[z[valid], y[valid], x[valid]] = 1
                        if not _safe_interaction(lambda: session.add_lasso_interaction(lassoMask, include_interaction=False)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add a lasso")

            if len(data["pos_scribbles"]) != 0:
                result_json["pos_scribbles"] = copy.deepcopy(data["pos_scribbles"])
                for scribble in data["pos_scribbles"]:
                    if not self.is_prompt_used(scribble, "pos_scribbles"):
                        self.add_prompt(scribble, "pos_scribbles")
                        scribble = clean_and_densify_polyline(scribble)
                        scribbleMask = np.zeros(img_np.shape[1:], dtype=np.uint8)
                        filled_indices = np.round(np.asarray(scribble)).astype(int)
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            filled_indices[:, 2] = img_np.shape[1] - 1 - filled_indices[:, 2]

                        kernel = spherical_kernel(radius=1)
                        kz, ky, kx = kernel.shape
                        offset_z, offset_y, offset_x = kz // 2, ky // 2, kx // 2
                        for x, y, z in filled_indices:
                            z0, z1 = z - offset_z, z + offset_z + 1
                            y0, y1 = y - offset_y, y + offset_y + 1
                            x0, x1 = x - offset_x, x + offset_x + 1
                            z0c, z1c = max(z0, 0), min(z1, scribbleMask.shape[0])
                            y0c, y1c = max(y0, 0), min(y1, scribbleMask.shape[1])
                            x0c, x1c = max(x0, 0), min(x1, scribbleMask.shape[2])
                            kz0, kz1 = z0c - z0, z1c - z0
                            ky0, ky1 = y0c - y0, y1c - y0
                            kx0, kx1 = x0c - x0, x1c - x0
                            scribbleMask[z0c:z1c, y0c:y1c, x0c:x1c] |= kernel[kz0:kz1, ky0:ky1, kx0:kx1]

                        scribble_start = time.time()
                        if not _safe_interaction(lambda: session.add_scribble_interaction(scribbleMask, include_interaction=True)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info(f"only for add scribble: {time.time() - scribble_start} secs")
                        logger.info(f"just after add scribble: {time.time() - start} secs")
                        logger.info("Add a scribble")

            if len(data["neg_scribbles"]) != 0:
                result_json["neg_scribbles"] = copy.deepcopy(data["neg_scribbles"])
                for scribble in data["neg_scribbles"]:
                    if not self.is_prompt_used(scribble, "neg_scribbles"):
                        self.add_prompt(scribble, "neg_scribbles")
                        scribble = clean_and_densify_polyline(scribble)
                        scribbleMask = np.zeros(img_np.shape[1:], dtype=np.uint8)
                        filled_indices = np.round(np.asarray(scribble)).astype(int)
                        if instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2:
                            filled_indices[:, 2] = img_np.shape[1] - 1 - filled_indices[:, 2]

                        kernel = spherical_kernel(radius=1)
                        kz, ky, kx = kernel.shape
                        offset_z, offset_y, offset_x = kz // 2, ky // 2, kx // 2
                        for x, y, z in filled_indices:
                            z0, z1 = z - offset_z, z + offset_z + 1
                            y0, y1 = y - offset_y, y + offset_y + 1
                            x0, x1 = x - offset_x, x + offset_x + 1
                            z0c, z1c = max(z0, 0), min(z1, scribbleMask.shape[0])
                            y0c, y1c = max(y0, 0), min(y1, scribbleMask.shape[1])
                            x0c, x1c = max(x0, 0), min(x1, scribbleMask.shape[2])
                            kz0, kz1 = z0c - z0, z1c - z0
                            ky0, ky1 = y0c - y0, y1c - y0
                            kx0, kx1 = x0c - x0, x1c - x0
                            scribbleMask[z0c:z1c, y0c:y1c, x0c:x1c] |= kernel[kz0:kz1, ky0:ky1, kx0:kx1]

                        if not _safe_interaction(lambda: session.add_scribble_interaction(scribbleMask, include_interaction=False)):
                            return "/code/predictions/reset.nii.gz", final_result_json
                        logger.info("Add a scribble")

            results = session.target_buffer.clone()
            pred = results.numpy()
            nninter_elapsed = time.time() - start
            logger.info(f"nninter latency : {nninter_elapsed} (sec)")
            final_result_json["prompt_info"] = result_json
            final_result_json["nninter_elapsed"] = nninter_elapsed
            final_result_json["flipped"] = bool(instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2)
            final_result_json["label_name"] = f"nninter_pred_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            logger.info(f"final_result_json info: {final_result_json}")
            logger.info(f"just before pred and return: {time.time() - start} secs")
            return pred, final_result_json

        if nnInter is False:
            medsam2 = data["medsam2"]
            if medsam2 == "medsam2":
                predictor = predictor_med
            elif medsam2 == "sam3":
                if predictor_sam3 is None:
                    logger.error(f"SAM3 model not available. Checkpoint not found at {sam3_checkpoint}.")
                    return "/code/predictions/sam3_not_found.nii.gz", final_result_json
                predictor = predictor_sam3
            else:
                predictor = predictor_sam2

            start = time.time()
            result_json["pos_points"] = copy.deepcopy(data["pos_points"])
            result_json["neg_points"] = copy.deepcopy(data["neg_points"])
            result_json["pos_boxes"] = copy.deepcopy(data["pos_boxes"])

            len_z = img.GetSize()[2]
            len_y = img.GetSize()[1]
            len_x = img.GetSize()[0]
            logger.info(f"len Z Y X: {len_z}, {len_y}, {len_x}")

            dicom_dir = data["image"].split(".nii.gz")[0]

            # Text prompt detector disabled to avoid request-time failures
            if contrast_window is not None and contrast_center is not None:
                if len(data["texts"]) == 1 and data["texts"][0] != "" and data["texts"][0] != {}:
                    logger.warning("Text prompt detector is disabled in this build")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    inference_state = predictor.init_state(
                        video_path=img,
                        clip_low=contrast_center - contrast_window / 2,
                        clip_high=contrast_center + contrast_window / 2,
                    )
            else:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    inference_state = predictor.init_state(video_path=img)

            ann_obj_id = 1
            video_segments = {}

            ann_frame_list = np.array(list(map(lambda x: x[2], result_json["pos_points"])), dtype=np.int16)
            ann_frame_list_neg = np.array(list(map(lambda x: x[2], result_json["neg_points"])), dtype=np.int16)
            ann_frame_list = np.unique(np.concatenate((ann_frame_list, ann_frame_list_neg)))

            if "pos_boxes" not in result_json:
                result_json["pos_boxes"] = []
            if len(result_json["pos_boxes"]) != 0:
                ann_frame_list_box = np.array(list(map(lambda x: x[2], [x for xs in result_json["pos_boxes"] for x in xs])), dtype=np.int16)
                ann_frame_list = np.unique(np.concatenate((ann_frame_list, ann_frame_list_box)))

            for i in range(len(ann_frame_list)):
                dicom_filenames = reader.GetGDCMSeriesFileNames(dicom_dir)
                dcm_img_sample = dcmread(dicom_filenames[0], stop_before_pixels=True)
                dcm_img_sample_2 = dcmread(dicom_filenames[1], stop_before_pixels=True)
                instanceNumber = dcm_img_sample[0x00200013].value if 0x00200013 in dcm_img_sample.keys() else None
                instanceNumber2 = dcm_img_sample_2[0x00200013].value if 0x00200013 in dcm_img_sample_2.keys() else None
                logger.info(f"Prompt First InstanceNumber: {instanceNumber}")
                logger.info(f"Prompt Second InstanceNumber: {instanceNumber2}")

                ann_frame_idx = ann_frame_list[i] if (instanceNumber is not None and instanceNumber2 is not None and instanceNumber < instanceNumber2) else len_z - 1 - ann_frame_list[i]
                value = ann_frame_list[i]
                logger.info(f"z axis slice: value: {value}")
                pos_points = np.array([p[0:2] for p in result_json["pos_points"] if p[2] == value], dtype=np.int16)
                neg_points = np.array([p[0:2] for p in result_json["neg_points"] if p[2] == value], dtype=np.int16)
                pre_boxes = np.array([b for b in result_json["pos_boxes"] if b[0][2] == value], dtype=np.int16)

                if len(neg_points) > 0 and len(pos_points) > 0:
                    points = np.concatenate((pos_points, neg_points), axis=0)
                    labels = np.array([1] * len(pos_points) + [0] * len(neg_points), np.int32)
                elif len(pos_points) > 0:
                    points = pos_points
                    labels = np.array([1] * len(points), np.int32)
                elif len(neg_points) > 0:
                    points = neg_points
                    labels = np.array([0] * len(points), np.int32)
                else:
                    points = np.array([], dtype=np.int16)
                    labels = np.array([], dtype=np.int32)

                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if len(pre_boxes) != 0:
                        boxes = pre_boxes[:, :, :-1].reshape(pre_boxes.shape[0], -1)
                        logger.info(f"ann_frame_list: {ann_frame_list}")
                        logger.info(f"ann_frame_idx: {ann_frame_idx}")
                        if medsam2 == "sam3":
                            _, out_obj_ids, _, out_mask_logits = predictor.add_new_points_or_box(
                                inference_state=inference_state,
                                frame_idx=ann_frame_idx,
                                obj_id=ann_obj_id,
                                points=points,
                                labels=labels,
                                box=boxes,
                            )
                        else:
                            _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                                inference_state=inference_state,
                                frame_idx=ann_frame_idx,
                                obj_id=ann_obj_id,
                                points=points,
                                labels=labels,
                                box=boxes,
                            )
                    else:
                        if medsam2 == "sam3":
                            _, out_obj_ids, _, out_mask_logits = predictor.add_new_points_or_box(
                                inference_state=inference_state,
                                frame_idx=ann_frame_idx,
                                obj_id=ann_obj_id,
                                points=points,
                                labels=labels,
                            )
                        else:
                            _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                                inference_state=inference_state,
                                frame_idx=ann_frame_idx,
                                obj_id=ann_obj_id,
                                points=points,
                                labels=labels,
                            )

                if "one" in data:
                    video_segments[ann_frame_idx] = {
                        out_obj_id: (out_mask_logits[j] > 0.0).cpu().numpy()
                        for j, out_obj_id in enumerate(out_obj_ids)
                    }

            if "one" not in data:
                if medsam2 == "sam3":
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        for out_frame_idx, out_obj_ids, _, out_mask_logits, _ in predictor.propagate_in_video(
                            inference_state,
                            start_frame_idx=0,
                            max_frame_num_to_track=None,
                            reverse=False,
                            propagate_preflight=True,
                        ):
                            video_segments[out_frame_idx] = {
                                out_obj_id: (out_mask_logits[j] > 0.0).cpu().numpy()
                                for j, out_obj_id in enumerate(out_obj_ids)
                            }
                else:
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                            inference_state,
                            start_frame_idx=0,
                            reverse=False,
                        ):
                            video_segments[out_frame_idx] = {
                                out_obj_id: (out_mask_logits[j] > 0.0).cpu().numpy()
                                for j, out_obj_id in enumerate(out_obj_ids)
                            }

            pred = np.zeros((len_z, len_y, len_x))
            for i in video_segments.keys():
                pred[i] = video_segments[i][1][0].astype(int)

            sam_elapsed = time.time() - start
            logger.info(f"sam latency : {sam_elapsed} (sec)")
            final_result_json["prompt_info"] = result_json
            final_result_json["sam_elapsed"] = sam_elapsed
            final_result_json["flipped"] = bool(instanceNumber is not None and instanceNumber2 is not None and instanceNumber > instanceNumber2)

            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            if medsam2 == "medsam2":
                final_result_json["label_name"] = f"medsam2_pred_{timestamp}"
            elif medsam2 == "sam3":
                final_result_json["label_name"] = f"sam3_pred_{timestamp}"
            else:
                final_result_json["label_name"] = f"sam2_pred_{timestamp}"

            logger.info(f"Result json info: {final_result_json}")
            return pred, final_result_json

    def run_pre_transforms(self, data: Dict[str, Any], transforms):
        pre_cache: List[Any] = []
        post_cache: List[Any] = []
        current = pre_cache
        cache_t = None
        for t in transforms:
            if isinstance(t, CacheTransformDatad):
                cache_t = t
                current = post_cache
            else:
                current.append(t)

        if cache_t is not None:
            class LoadFromCache:
                def __call__(self, data):
                    return cache_t.load(data)

            d = run_transforms(data, [LoadFromCache()], log_prefix="PRE", use_compose=False)
            if d is None:
                return run_transforms(data, transforms, log_prefix="PRE", use_compose=False)
            return run_transforms(d, post_cache, log_prefix="PRE", use_compose=False) if post_cache else d

        return run_transforms(data, transforms, log_prefix="PRE", use_compose=False)

    def run_invert_transforms(self, data: Dict[str, Any], pre_transforms, names):
        if names is None:
            return data

        pre_names = dict()
        transforms = []
        for t in reversed(pre_transforms):
            if hasattr(t, "inverse"):
                pre_names[t.__class__.__name__] = t
                transforms.append(t)

        if len(names) > 0:
            transforms = [pre_transforms[n if isinstance(n, str) else n.__name__] for n in names]

        d = copy.deepcopy(dict(data))
        d[self.input_key] = data[self.output_label_key]
        d = run_transforms(d, transforms, inverse=True, log_prefix="INV")
        data[self.output_label_key] = d[self.input_key]
        return data

    def run_post_transforms(self, data: Dict[str, Any], transforms):
        return run_transforms(data, transforms, log_prefix="POST")

    def clear_cache(self):
        self._networks.clear()

    def _get_network(self, device, data):
        path = self.get_path()
        logger.info(f"Infer model path: {path}")

        if data and self._config.get("model_filename"):
            model_filename = data.get("model_filename")
            model_filename = model_filename if isinstance(model_filename, str) else model_filename[0]
            user_path = os.path.join(os.path.dirname(self.path[0]), model_filename)
            if user_path and os.path.exists(user_path):
                path = user_path
                logger.info(f"Using <User> provided model_file: {user_path}")
            else:
                logger.info(f"Ignoring <User> provided model_file (not valid): {user_path}")

        if not path and not self.network:
            if self.type == InferType.SCRIBBLES:
                return None
            raise MONAILabelException(MONAILabelError.INFERENCE_ERROR, f"Model Path ({self.path}) does not exist/valid")

        cached = self._networks.get(device)
        statbuf = os.stat(path) if path else None
        network = None
        if cached:
            if statbuf and statbuf.st_mtime == cached[1]:
                network = cached[0]
            elif statbuf:
                logger.warning(f"Reload model from cache.  Prev ts: {cached[1]}; Current ts: {statbuf.st_mtime}")

        if network is None:
            if self.network:
                network = copy.deepcopy(self.network)
                network.to(torch.device(device))
                if path:
                    checkpoint = torch.load(path, map_location=torch.device(device))
                    model_state_dict = checkpoint.get(self.model_state_dict, checkpoint)
                    if set(self.network.state_dict().keys()) != set(checkpoint.keys()):
                        logger.warning(
                            f"Checkpoint keys don't match network.state_dict()! Items that exist in only one dict but not in the other: {set(self.network.state_dict().keys()) ^ set(checkpoint.keys())}"
                        )
                        logger.warning(
                            "The run will now continue unless load_strict is set to True. If loading fails or the network behaves abnormally, please check the loaded weights"
                        )
                    network.load_state_dict(model_state_dict, strict=self.load_strict)
            else:
                network = torch.jit.load(path, map_location=torch.device(device))

            if self.train_mode:
                network.train()
            else:
                network.eval()
            self._networks[device] = (network, statbuf.st_mtime if statbuf else 0)

        return network

    def run_inferer(self, data: Dict[str, Any], convert_to_batch=True, device="cuda"):
        inferer = self.inferer(data)
        logger.info(f"Inferer:: {device} => {inferer.__class__.__name__} => {inferer.__dict__}")

        network = self._get_network(device, data)
        if network:
            inputs = data[self.input_key]
            inputs = inputs if torch.is_tensor(inputs) else torch.from_numpy(inputs)
            inputs = inputs[None] if convert_to_batch else inputs
            inputs = inputs.to(torch.device(device))

            with torch.no_grad():
                outputs = inferer(inputs, network)

            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            if convert_to_batch:
                if isinstance(outputs, dict):
                    outputs_d = decollate_batch(outputs)
                    outputs = outputs_d[0]
                else:
                    outputs = outputs[0]

            data[self.output_label_key] = outputs
        else:
            data = run_transforms(data, inferer, log_prefix="INF", log_name="Inferer")
        return data

    def run_detector(self, data: Dict[str, Any], convert_to_batch=True, device="cuda"):
        detector = self.detector(data)
        if detector is None:
            raise ValueError("Detector is Not Provided")

        if hasattr(detector, "inferer"):
            logger.info(f"Detector Inferer:: {device} => {detector.inferer.__class__.__name__} => {detector.inferer.__dict__}")

        network = self._get_network(device, data)
        if network:
            inputs = data[self.input_key]
            inputs = inputs if torch.is_tensor(inputs) else torch.from_numpy(inputs)
            inputs = inputs[None] if convert_to_batch else inputs
            inputs = inputs.to(torch.device(device))

            if hasattr(detector, "network"):
                detector.network = network
            else:
                logger.warning("Detector has no 'network' attribute defined; Running without pretrained network")

            with torch.no_grad():
                if callable(getattr(detector, "eval", None)):
                    detector.eval()
                network.eval()
                outputs = detector(inputs, use_inferer=True)

            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            if convert_to_batch:
                if isinstance(outputs, dict):
                    outputs_d = decollate_batch(outputs)
                    outputs = outputs_d[0]
                else:
                    outputs = outputs[0]

            if isinstance(outputs, dict):
                data.update(outputs)
            else:
                data[self.output_label_key] = outputs
        return data

    def writer(self, data: Dict[str, Any], extension=None, dtype=None) -> Tuple[Any, Any]:
        logger.info("Writing Result...")
        if extension is not None:
            data["result_extension"] = extension
        if dtype is not None:
            data["result_dtype"] = dtype
        if self.labels is not None:
            data["labels"] = self.labels

        if self.type == InferType.CLASSIFICATION:
            if isinstance(self.labels, dict):
                label_names = {v: k for k, v in self.labels.items()}
            else:
                label_names = {v: k for v, k in enumerate(self.labels)} if isinstance(self.labels, Sequence) else None
            cw = ClassificationWriter(label=self.output_label_key, label_names=label_names)
            return cw(data)

        if self.type == InferType.DETECTION:
            dw = DetectionWriter()
            return dw(data)

        writer = Writer(label=self.output_label_key, json=self.output_json_key)
        return writer(data)

    def clear(self):
        self._networks.clear()

    def set_loglevel(self, level: str):
        logger.setLevel(level.upper())
