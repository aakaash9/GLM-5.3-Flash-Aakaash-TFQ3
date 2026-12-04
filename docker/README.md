# TensorFold 1.3.8 runtime image

`./start.sh` builds this Dockerfile on Spark One when an image matching the recipe's build inputs is missing. BuildKit pulls the pinned public NVIDIA CUDA 13.3.1 builder and runtime manifests, checks the Zig 0.17.0 archive hash, and checks out TensorFold v1.3.8 at `fb00ac31e4823c7370006a51f60b2727c997a205`. The build compiles the native server and xgrammar for ARM64 GB10 (`sm_121`). It includes the pinned JPEG and WebP decoders, RDMA libraries, and NCCL 2.30.7 or newer.

The build applies the two patches in `patches/engine/` in filename order. The FP8 paged KV port applies first, followed by the grouped and sliced TFQ3 prefill changes. The Dockerfile pins the source and dependencies and records the exact build inputs in `/opt/tensorfold/BUILD-INFO`.

The launcher derives the default local image tag from the source, Dockerfile, ordered patches and build options. It sends that image to any worker with a missing or different copy and checks the content on all four Sparks. Model and drafter snapshots are mounted read-only from each Spark's Hugging Face cache. [Setup and launch](../README.md)
