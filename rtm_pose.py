"""Single-person pose estimation with YOLOX and RTMPose."""
import sys
from pathlib import Path

import cv2
import numpy as np

RTMPOSE_CHECKPOINT = "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx"
YOLOX_CHECKPOINT = "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
RTM_CACHE = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
ORT_CUDA = Path(__file__).resolve().parent / "data" / "ort-cuda"
if (ORT_CUDA / "onnxruntime" / "__init__.py").is_file():
    sys.path.insert(0, str(ORT_CUDA))
RTM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
RTM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


class RtmPose:
    """Run the cached YOLOX HumanArt detector and RTMPose SimCC checkpoint."""

    def __init__(self, path, detector, *, require_cuda=False):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls()
            providers.insert(0, ("CUDAExecutionProvider", {
                "cudnn_conv_algo_search": "HEURISTIC",
            }))
        elif require_cuda:
            raise RuntimeError("Установите CUDA-версию ONNX Runtime. Команда есть в README.md.")
        self.pose = ort.InferenceSession(str(path), options, providers=providers)
        self.detector = ort.InferenceSession(str(detector), options, providers=providers)
        cuda = all(session.get_providers()[0] == "CUDAExecutionProvider" for session in (self.pose, self.detector))
        if require_cuda and not cuda:
            raise RuntimeError("ONNX Runtime не смог загрузить CUDA для YOLOX и RTMPose. Проверьте драйвер, CUDA и cuDNN.")
        self.device = "CUDA (ONNX)" if cuda else "CPU (ONNX)"

    @staticmethod
    def run(session, image):
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        return session.run(None, {session.get_inputs()[0].name: tensor})

    def person_box(self, image):
        height, width = image.shape[:2]
        ratio = 640 / max(height, width)
        resized = cv2.resize(image, (max(1, int(width * ratio)), max(1, int(height * ratio))))
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        detections, labels = self.run(self.detector, padded)
        people = detections[0][(labels[0] == 0) & (detections[0, :, 4] > .3)]
        if not len(people):
            return None
        return people[people[:, 4].argmax(), :4] / ratio

    def predict(self, image, manual_box):
        if manual_box:
            box = np.array([0, 0, image.shape[1], image.shape[0]])
        else:
            box = self.person_box(image)
        return self.estimate(image, box)

    def estimate(self, image, box):
        if box is None:
            return np.empty((0, 3))
        center = (box[:2] + box[2:]) / 2
        width, height = (box[2:] - box[:2]) * 1.25
        scale = max(width / 192, height / 256)
        corner = center - np.array([192, 256]) * scale / 2
        matrix = np.array([[1 / scale, 0, -corner[0] / scale],
                           [0, 1 / scale, -corner[1] / scale]])
        crop = cv2.warpAffine(image, matrix, (192, 256))
        normalized = (crop.astype(np.float32) - RTM_MEAN) / RTM_STD
        simcc_x, simcc_y = self.run(self.pose, normalized)
        coordinates = np.column_stack((simcc_x[0].argmax(axis=1), simcc_y[0].argmax(axis=1)))
        scores = np.minimum(simcc_x[0].max(axis=1), simcc_y[0].max(axis=1))
        return np.column_stack((coordinates * (scale / 2) + corner, scores))
