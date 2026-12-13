"""Windows benchmark bundle only. Configure the process before models load."""
import os
import sys

cuda_bin = os.path.join(sys._MEIPASS, "cuda")
os.environ["PATH"] = cuda_bin + os.pathsep + os.environ["PATH"]
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
sys._kestrel_cuda_dll_dir = os.add_dll_directory(cuda_bin)

from kestrel_analyzer import ml
from kestrel_analyzer.ml import providers

ml.GPU_EP = "CUDAExecutionProvider"
providers.GPU_GRAPH_EPS = providers.GPU_GRAPH_EPS | {ml.GPU_EP}
