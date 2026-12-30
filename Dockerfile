# Tested arm64 digest: vllm/vllm-openai@sha256:ce45dd793a54d8e74a5ff4d705ec2ae56017f310834156f297318d966d821cec (vLLM 0.36.0rc1.dev1139+g17d1fbeb2)
FROM vllm/vllm-openai:nightly
ENV TORCH_CUDA_ARCH_LIST="12.1a"
ENV B12X_ROCE_CACHE_DIR="/opt/spark-patches/roce-cache"

COPY patches/apply_b12x_roce_comm.py /opt/spark-patches/apply_b12x_roce_comm.py
COPY patches/apply_sm121_qwen4.py /opt/spark-patches/apply_sm121_qwen4.py
RUN python3 /opt/spark-patches/apply_b12x_roce_comm.py && \
    python3 /opt/spark-patches/apply_sm121_qwen4.py && \
    python3 -c "from flashinfer.experimental.b12x.comm.roce._proxy import _build; print('Prebuilt RoCEnante proxy:', _build())"
