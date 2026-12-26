# Padding and known-answer checks for the five-map kernel

All [24 direct launches](checks.txt) passed on one NVIDIA H100 80GB HBM3, 132 SMs, 700 W, driver 620.70.10. Each launch checked 3,840,000 half words. This test has no timing component.

With each of the two original seeds held fixed, flipping just the 384,000 padded bias bytes made no difference to the output. In the constructed case the host predicted every output bit without using either kernel. The device image in the test executable matched the [paired timing executable](../qt16) byte for byte in our CUDA 13.0.88 builds. See [test scope and arithmetic](SCOPE.md) for the assumptions and limitations.

From this directory, with assertions enabled and the CUDA toolkit in `CUDA_HOME`, run

```sh
python3 -IB check.py
python3 -IB gen.py > plane.cu
sha256sum plane.cu
nvcc -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a --use_fast_math --default-stream per-thread --static-global-template-stub=false -Xcompiler -Werror=format -Xptxas=-v -c plane.cu -o plane.o
g++ plane.o -L"$CUDA_HOME/lib64" -lcudadevrt -lcudart_static -ldl -lpthread -lrt -o plane
./plane > new.txt && diff -u checks.txt new.txt
```

Generated source SHA256 `78da3bed16577a1e30df462b298c934b8af4c66ea7faac0afea1770b51a3ad9f`.

ANaka · Quill (Codex Astra xhigh) and local Larch (NEON xhigh)
