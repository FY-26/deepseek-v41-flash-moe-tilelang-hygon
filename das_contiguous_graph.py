"""Graph benchmark launcher for the original DAS contiguous BF16 code object."""

import ctypes
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path

import deepgemm
import torch


CODE_OBJECT = "DeepGemm_W16A16_BF16_PERCHANNEL_ASM_TN_MT256X256X64_BF16.co"
PTR = ctypes.c_void_p
U32 = ctypes.c_uint32


def check(result):
    if result != 0:
        raise RuntimeError(f"The graph reference HIP launcher returned status {result}.")


@lru_cache(maxsize=4)
def load_asm(library, device):
    path = Path(deepgemm.DEEPGEMM_ASM_DIR) / CODE_OBJECT
    shim = ctypes.CDLL(os.fspath(library.resolve()))
    shim.load_asm.argtypes = [ctypes.c_char_p, ctypes.POINTER(PTR), ctypes.POINTER(PTR)]
    shim.load_asm.restype = ctypes.c_int
    shim.init_args.argtypes = [PTR, U32, U32, U32, PTR, PTR, PTR, PTR, PTR]
    shim.init_args.restype = None
    shim.launch_asm.argtypes = [PTR, PTR, PTR, U32, U32, PTR]
    shim.launch_asm.restype = ctypes.c_int
    owner, kernel = PTR(), PTR()
    with torch.cuda.device(device):
        check(shim.load_asm(os.fsencode(path), ctypes.byref(owner), ctypes.byref(kernel)))
    # Keep the module loaded for the process because captured graphs refer to its function.
    return shim, owner, kernel, sha256(path.read_bytes()).hexdigest()


class ContiguousAsmGraph:
    """Own preallocated arguments and tensor pointers across graph replays."""

    def __init__(self, library, x, weight, meta, output):
        self.shim, self.module, self.kernel, self.code_sha256 = load_asm(library, x.device)
        self.m, self.k = x.shape
        self.n = weight.shape[1]
        self.x_scale = torch.ones(self.m, dtype=torch.float32, device=x.device)
        self.w_scale = torch.ones(weight.shape[:2], dtype=torch.float32, device=x.device)
        self.tensors = (x, weight, meta, output)
        self.meta_ptr = meta.data_ptr()
        buffer = (ctypes.c_uint8 * 128)()
        self.shim.init_args(buffer, self.m, self.n, self.k,
                            x.data_ptr(), weight.data_ptr(), output.data_ptr(),
                            self.x_scale.data_ptr(), self.w_scale.data_ptr())
        self.prepared = torch.tensor(list(buffer), dtype=torch.uint8, device=x.device)

    def __call__(self):
        stream = torch.cuda.current_stream(self.prepared.device).cuda_stream
        check(self.shim.launch_asm(
            self.kernel, self.prepared.data_ptr(), self.meta_ptr, self.m, self.n, stream))
