# syntax=docker/dockerfile:1
# x86_64 + CUDA 13.4 image for the RTX 5090 (sm_120a) target; not for the GB10 (aarch64,
# sm_121a), which builds from source on its own node image.

FROM nvidia/cuda:13.4.3-devel-ubuntu24.04 AS build

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        cmake \
        libavcodec-dev \
        libavformat-dev \
        libavutil-dev \
        libcurl4-openssl-dev \
        libhwloc-dev \
        libswscale-dev \
        liburing-dev \
        ninja-build \
        pkg-config \
        python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# The build stage has no driver, so the executable link resolves libninfer_ops.so's
# libcuda.so.1 dependency against the CUDA driver stub. The stub ships as libcuda.so only;
# give the linker the soname it looks for.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1

RUN cmake -S . -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DNINFER_TARGET=rtx5090 \
        -DNINFER_BUILD_APPS=ON \
        -DBUILD_TESTING=OFF \
        -DNINFER_BUILD_BENCHMARKS=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build /build --parallel --target ninfer ninfer-serve

# The binaries link libcuda.so.1, so run the image with the NVIDIA Container Toolkit
# (docker run --gpus all), which injects the host driver library.
FROM nvidia/cuda:13.4.3-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        libavcodec60 \
        libavformat60 \
        libavutil58 \
        libcurl4t64 \
        libhwloc15 \
        libswscale7 \
        liburing2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /build/apps/ninfer /usr/local/bin/ninfer
COPY --from=build /build/apps/ninfer-serve /usr/local/bin/ninfer-serve
# The binaries carry RUNPATH $ORIGIN/../lib, so /usr/local/bin/ninfer-serve finds these.
COPY --from=build /build/lib/ /usr/local/lib/

WORKDIR /workspace
EXPOSE 8080
STOPSIGNAL SIGTERM

CMD ["ninfer-serve", "--help"]
