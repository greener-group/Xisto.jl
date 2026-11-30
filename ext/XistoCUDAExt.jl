module XistoCUDAExt

# GPU placement of the legs (`refine!`'s `leg_devices`).

using CUDA
using Xisto

Xisto.cuda_array_type() = CuArray
Xisto.cuda_device_count() = CUDA.functional() ? length(CUDA.devices()) : 0
# `CUDA.device()` first: in a task with no CUDA state yet, `device!(f, i)` has nothing to
#   restore and would leave the task on device `i` (a later `:keep` leg in the same task
#   would then allocate there).
Xisto.with_cuda_device(f, ordinal::Integer) = (CUDA.device(); CUDA.device!(f, ordinal))
Xisto.cuda_array_ordinal(x::CuArray) = CUDA.deviceid(CUDA.device(x))
Xisto.cuda_array_ordinal(x) = nothing

end
